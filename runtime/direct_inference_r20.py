"""Packed model, kernels and evaluation inputs used by R21. Adapted for portable loading."""
import argparse
import hashlib
import json
import os
import resource
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path



import numpy as np
import torch
import torch.nn as nn
import triton
import triton.language as tl

DEST = Path(__file__).resolve().parent
PKG = Path(os.environ.get("MYRMEX_PACKAGE", DEST.parent)).expanduser().resolve()
DEV = "cuda:0"
JST = timezone(timedelta(hours=9))
RANK = 16
CASSETTES = ["general", "novel", "dialogue", "code"]
DEFAULT_ALPHA = {"general": 0.25, "novel": 0.5, "dialogue": 0.25, "code": 0.25}
DEADLINE_S = 6 * 3600


def now_jst():
    return datetime.now(JST).isoformat(timespec="seconds")


def log(*a):
    print(now_jst(), *a, flush=True)



def read_pack(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"R10PACK1", path
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        base = 16 + hlen
        blobs = {}
        for e in header["entries"]:
            f.seek(base + e["offset"])
            blob = f.read(e["bytes"])
            assert len(blob) == e["bytes"]
            assert hashlib.sha256(blob).hexdigest() == e["sha256"], e["name"]
            blobs[e["name"]] = blob
    return header, blobs


def read_uv(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"MYRMEXUV", path
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        base = 16 + hlen
        out = {}
        for e in header["entries"]:
            f.seek(base + e["offset"])
            blob = f.read(e["bytes"])
            assert hashlib.sha256(blob).hexdigest() == e["sha256"], e["unit"]
            m, n = e["shape"]
            assert e["rank"] == RANK
            arr = np.frombuffer(blob, dtype="<f2").astype("f")
            U = np.ascontiguousarray(arr[:m * RANK].reshape(m, RANK))
            V = np.ascontiguousarray(arr[m * RANK:].reshape(n, RANK))
            out[e["unit"]] = (U, V)
    assert len(out) == 35
    return out


def split_unit(e, blob):
    """Packed codes (uint8) + scales (fp16) on GPU; no dequantisation."""
    m, n = e["shape"]
    bits = 3 if e["option"] == "int3" else 4
    cb = (m * n * bits + 7) // 8
    assert cb + m * (n // 128) * 2 == len(blob), e["name"]
    codes = torch.from_numpy(np.frombuffer(blob[:cb], dtype=np.uint8).copy()).to(DEV)
    scales = torch.from_numpy(
        np.frombuffer(blob[cb:], dtype="<f2").copy()).to(DEV).view(m, n // 128)
    return codes, scales, bits


def recon_bf16(e, blob):
    """Reference restored BF16 weight (identical math to R19 CLI)."""
    m, n = e["shape"]
    bits = 3 if e["option"] == "int3" else 4
    cb = (m * n * bits + 7) // 8
    scales = np.frombuffer(blob[cb:], dtype="<f2").reshape(m, n // 128).astype("f")
    out = torch.empty((m, n), dtype=torch.bfloat16, device=DEV)
    rows = max(1, int(8_000_000 // max(n, 1)))
    for r0 in range(0, m, rows):
        r1 = min(m, r0 + rows)
        if bits == 4:
            raw = np.frombuffer(blob[:cb], dtype=np.uint8).reshape(m, n // 2)[r0:r1]
            codes = np.empty((r1 - r0, n), dtype=np.int8)
            codes[:, 0::2] = (raw & 15).astype(np.int8)
            codes[:, 1::2] = (raw >> 4).astype(np.int8)
            codes = np.where(codes >= 8, codes - 16, codes)
        else:
            raw = np.frombuffer(blob[:cb], dtype=np.uint8).reshape(
                m, (n // 8) * 3)[r0:r1].astype(np.uint32)
            w = raw.reshape(r1 - r0, n // 8, 3)
            word = w[:, :, 0] | (w[:, :, 1] << 8) | (w[:, :, 2] << 16)
            codes = np.empty((r1 - r0, n // 8, 8), dtype=np.int16)
            for j in range(8):
                c = ((word >> (3 * j)) & 7).astype(np.int16)
                codes[:, :, j] = np.where(c >= 4, c - 8, c)
            codes = codes.reshape(r1 - r0, n)
        c = torch.from_numpy(codes.reshape(r1 - r0, n // 128, 128).astype("f")).to(DEV)
        s = torch.from_numpy(scales[r0:r1].reshape(r1 - r0, n // 128, 1)).to(DEV)
        out[r0:r1] = (c * s).reshape(r1 - r0, n).to(torch.bfloat16)
        del c, s
    return out


# ---------------- Triton direct kernels ----------------
@triton.jit
def _packed_mm_kernel(x_ptr, codes_ptr, scales_ptr, y_ptr, M, N, K,
                      sxm, sym,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BITS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    offs_k = tl.arange(0, 128)
    for k0 in range(0, K, 128):
        scale = tl.load(scales_ptr + offs_n * (K // 128) + (k0 // 128),
                        mask=mask_n, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs_m[:, None] * sxm + k0 + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0)
        if BITS == 4:
            offs_b = tl.arange(0, 64)
            b = tl.load(codes_ptr + offs_n[:, None] * (K // 2) + (k0 // 2)
                        + offs_b[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
            lo = b & 15
            hi = (b >> 4) & 15
            lo = tl.where(lo >= 8, lo - 16, lo)
            hi = tl.where(hi >= 8, hi - 16, hi)
            code = tl.interleave(lo, hi)
        else:
            offs_g = tl.arange(0, 16)
            base = (codes_ptr + offs_n[:, None] * ((K // 8) * 3)
                    + ((k0 // 8) * 3) + offs_g[None, :] * 3)
            b0 = tl.load(base, mask=mask_n[:, None], other=0).to(tl.int32)
            b1 = tl.load(base + 1, mask=mask_n[:, None], other=0).to(tl.int32)
            b2 = tl.load(base + 2, mask=mask_n[:, None], other=0).to(tl.int32)
            word = b0 | (b1 << 8) | (b2 << 16)
            c0 = (word >> 0) & 7
            c0 = tl.where(c0 >= 4, c0 - 8, c0)
            c1 = (word >> 3) & 7
            c1 = tl.where(c1 >= 4, c1 - 8, c1)
            c2 = (word >> 6) & 7
            c2 = tl.where(c2 >= 4, c2 - 8, c2)
            c3 = (word >> 9) & 7
            c3 = tl.where(c3 >= 4, c3 - 8, c3)
            c4 = (word >> 12) & 7
            c4 = tl.where(c4 >= 4, c4 - 8, c4)
            c5 = (word >> 15) & 7
            c5 = tl.where(c5 >= 4, c5 - 8, c5)
            c6 = (word >> 18) & 7
            c6 = tl.where(c6 >= 4, c6 - 8, c6)
            c7 = (word >> 21) & 7
            c7 = tl.where(c7 >= 4, c7 - 8, c7)
            cat = tl.cat(tl.cat(tl.cat(c0, c1), tl.cat(c2, c3)),
                         tl.cat(tl.cat(c4, c5), tl.cat(c6, c7)))
            code = tl.reshape(
                tl.permute(tl.reshape(cat, (8, BLOCK_N, 16)), (1, 2, 0)),
                (BLOCK_N, 128))
        # in-register dequantise; BF16 rounding matches restored base weight
        w = (code.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w))
    tl.store(y_ptr + offs_m[:, None] * sym + offs_n[None, :],
             acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def packed_mm(x, codes, scales, bits, block_m=None, block_n=64, warps=4):
    M, K = x.shape
    N = scales.shape[0]
    assert K % 128 == 0
    if block_m is None:
        block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _packed_mm_kernel[grid](x, codes, scales, y, M, N, K,
                            x.stride(0), y.stride(0),
                            BLOCK_M=block_m, BLOCK_N=block_n, BITS=bits,
                            num_warps=warps, num_stages=2)
    return y


@triton.jit
def _gather_kernel(ids_ptr, codes_ptr, scales_ptr, y_ptr, K):
    pid = tl.program_id(0)
    tok = tl.load(ids_ptr + pid)
    offs_k = tl.arange(0, 128)
    for k0 in range(0, K, 128):
        scale = tl.load(scales_ptr + tok * (K // 128) + (k0 // 128)).to(tl.float32)
        cols = k0 + offs_k
        group = cols // 8
        j = cols % 8
        byte_base = tok * ((K // 8) * 3) + group * 3
        b0 = tl.load(codes_ptr + byte_base).to(tl.int32)
        b1 = tl.load(codes_ptr + byte_base + 1).to(tl.int32)
        b2 = tl.load(codes_ptr + byte_base + 2).to(tl.int32)
        word = b0 | (b1 << 8) | (b2 << 16)
        code = (word >> (3 * j)) & 7
        code = tl.where(code >= 4, code - 8, code)
        w = (code.to(tl.float32) * scale).to(tl.bfloat16)
        tl.store(y_ptr + pid * K + cols, w)


class PackedLinear(nn.Module):
    """Linear layer whose weight stays packed; optional low-rank UV term."""

    def __init__(self, codes, scales, bits, unit_name):
        super().__init__()
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("uv_U", None, persistent=False)
        self.register_buffer("uv_V", None, persistent=False)
        self.bits = bits
        self.unit_name = unit_name
        self.out_features, self.in_features = scales.shape[0], scales.shape[1] * 128
        self.bias = None

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        x2 = x2.contiguous()
        y = packed_mm(x2, self.codes, self.scales, self.bits)
        if self.uv_U is not None:
            y = (y.float() + (x2.float() @ self.uv_V) @ self.uv_U.T).to(torch.bfloat16)
        return y.reshape(*shape[:-1], self.out_features)

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, "
                f"bits={self.bits}, unit={self.unit_name}, packed=True")


class PackedEmbedding(nn.Module):
    """INT3 embedding; only selected rows are dequantised."""

    def __init__(self, codes, scales, bits):
        super().__init__()
        assert bits == 3
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.num_embeddings = scales.shape[0]
        self.embedding_dim = scales.shape[1] * 128
        self.padding_idx = None

    def forward(self, ids):
        flat = ids.reshape(-1).to(torch.int32).contiguous()
        y = torch.empty((flat.numel(), self.embedding_dim),
                        dtype=torch.bfloat16, device=ids.device)
        if flat.numel():
            _gather_kernel[(flat.numel(),)](flat, self.codes, self.scales, y,
                                            self.embedding_dim, num_warps=4)
        return y.reshape(*ids.shape, self.embedding_dim)


# ---------------- shared eval texts ----------------
PROMPTS = [
    "昔々、山のふもとの小さな村に、星を集めるのが好きな少女が住んでいました。ある夜、彼女は",
    "The history of the steam engine begins in the first century AD, but it was not until",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    "「ねえ、明日の天気はどうなるかな」「予報では晴れるらしいよ。だから」",
]
TEXTS = [
    ("novel_ja", "雨上がりの駅前は、濡れたアスファルトが夕日の色を映して光っていた。"
     "少女は傘を閉じ、改札の向こうで手を振る友人の姿を探した。電車の到着を知らせる"
     "アナウンスが響き、人々が一斉に動き出す。その流れの中で、彼女だけが少し立ち止まり、"
     "空を見上げた。雲の切れ間から差す光は、明日がきっと良い日になることを約束している"
     "ようだった。彼女は小さく笑って、友人のもとへ駆け出した。"),
    ("dialogue_ja", "「おはよう、今日は早いね」「うん、昨日のうちに準備を済ませたから」"
     "「助かるよ。じゃあ、まず資料の確認から始めようか」「いいよ。数字の部分は私が見ておいた」"
     "「ありがとう。午後からは会議が二つあるから、午前中に終わらせたいね」"
     "「分かった。では十時までに一度集まろう」"),
    ("english", "The city library had stood on the same corner for more than a hundred years. "
     "Its reading room smelled of old paper and polished wood, and every morning the same "
     "students claimed the same tables by the tall windows. When the council announced that "
     "the building would be renovated, some residents feared that its character would be lost. "
     "The architects, however, promised to preserve the facade and the great staircase, while "
     "adding quiet rooms where anyone could work late into the evening."),
    ("code", "import json\nfrom pathlib import Path\n\ndef load_records(path):\n"
     "    records = []\n    for line in Path(path).read_text().splitlines():\n"
     "        if line.strip():\n            records.append(json.loads(line))\n"
     "    return records\n\ndef summarise(records):\n    total = sum(r['value'] for r in records)\n"
     "    return {'count': len(records), 'total': total, 'mean': total / max(len(records), 1)}\n"),
]
PERF_SENTENCE = ("モデル圧縮の研究では、重みを小さく保ちながら生成の品質を維持することが重要である。"
                 "直接推論では圧縮された重みを展開せずに演算し、メモリ使用量と速度を測る。")



def memory_now():
    return dict(
        current_allocated_gib=torch.cuda.memory_allocated(DEV) / 2**30,
        peak_allocated_gib=torch.cuda.max_memory_allocated(DEV) / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved(DEV) / 2**30,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)


def audit_params(model):
    cats = {}
    largest = []
    for name, p in model.named_parameters():
        dev = str(p.device)
        b = p.numel() * p.element_size() if dev != "meta" else 0
        key = name.split(".")[0] + "." + (name.split(".")[1] if "." in name else "")
        cats[key] = cats.get(key, 0) + b
        largest.append((b, name, tuple(p.shape), dev, str(p.dtype)))
    largest.sort(reverse=True)
    buffers = {}
    for name, buf in model.named_buffers():
        dev = str(buf.device)
        b = buf.numel() * buf.element_size() if dev != "meta" else 0
        buffers[name] = dict(bytes=b, shape=list(buf.shape), device=dev,
                             dtype=str(buf.dtype))
    return dict(param_bytes_by_prefix=cats,
                total_param_bytes=sum(cats.values()),
                total_buffer_bytes=sum(v["bytes"] for v in buffers.values()),
                largest_params=[dict(bytes=b, name=n, shape=list(s), device=d, dtype=dt)
                                for b, n, s, d, dt in largest[:10]],
                buffers=buffers)


class DirectModel:
    def __init__(self):
        t_start = time.time()
        self.timing = {}
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
        torch.cuda.set_device(0)
        torch.empty(1, device=DEV)  # initialise CUDA before peak reset
        torch.cuda.reset_peak_memory_stats(DEV)
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(str(PKG), local_files_only=True)
        config = AutoConfig.from_pretrained(str(PKG), local_files_only=True)
        self.timing["tokenizer_config_s"] = time.time() - t

        t = time.time()
        header, blobs = read_pack(PKG / "shared_base.pack")
        self.timing["pack_read_verify_s"] = time.time() - t

        t = time.time()
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
        self.model = model
        self.timing["model_construct_meta_s"] = time.time() - t

        # owner map for protected tensors
        owner = {}
        for name, module in model.named_modules():
            for pname in list(module._parameters):
                owner[f"{name}.{pname}" if name else pname] = (module, pname, "_parameters")
            for bname in list(module._buffers):
                owner[f"{name}.{bname}" if name else bname] = (module, bname, "_buffers")

        t = time.time()
        self.general = read_uv(PKG / "general.myrmexuv")
        self.specialists = {c: read_uv(PKG / f"specialist_{c}.myrmexuv")
                            for c in CASSETTES}
        self.targets = sorted(self.general.keys())
        self.timing["uv_read_verify_s"] = time.time() - t

        t = time.time()
        self.packed_modules = {}
        self.resident = dict(codes_bytes=0, scales_bytes=0, protected_bytes=0,
                             units=0, int3_units=0, int4_units=0)
        embed_mod = None
        for e in header["entries"]:
            if e["kind"] == "config":
                continue
            blob = blobs[e["name"]]
            if e["kind"] == "unit":
                codes, scales, bits = split_unit(e, blob)
                self.resident["codes_bytes"] += codes.numel()
                self.resident["scales_bytes"] += scales.numel() * 2
                self.resident["units"] += 1
                self.resident["int3_units" if bits == 3 else "int4_units"] += 1
                if e["name"] == "embed":
                    embed_mod = PackedEmbedding(codes, scales, bits)
                    self._replace("model.language_model.embed_tokens", embed_mod)
                    lm = PackedLinear(codes, scales, bits, "embed(lm_head)")
                    self._replace("lm_head", lm)
                    self.packed_modules["embed"] = embed_mod
                    self.packed_modules["lm_head"] = lm
                else:
                    mod = PackedLinear(codes, scales, bits, e["name"])
                    self._replace(e["tensor"][:-len(".weight")], mod)
                    self.packed_modules[e["name"]] = mod
            elif e["kind"] == "protected":
                dt = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16}[e["dtype"]]
                arr = np.frombuffer(blob, dtype=dt).copy()
                w = torch.from_numpy(arr)
                if e["dtype"] == "BF16":
                    w = w.view(torch.bfloat16)
                w = w.reshape(e["shape"]).to(DEV)
                self.resident["protected_bytes"] += w.numel() * w.element_size()
                module, attr, kind = owner[e["name"]]
                store = getattr(module, kind)
                store[attr] = (nn.Parameter(w, requires_grad=False)
                               if kind == "_parameters" else w)
        del blobs
        self.timing["packed_install_s"] = time.time() - t

        # rotary inv_freq must be real values on GPU (meta construction)
        rotary = model.model.language_model.rotary_emb
        inv_freq, _ = rotary.compute_default_rope_parameters(
            rotary.config, device=DEV)
        rotary.inv_freq = inv_freq
        rotary.original_inv_freq = inv_freq.clone()

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.cassette = None
        self.alpha = 0.0
        t = time.time()
        self.switch("none")
        self.timing["initial_switch_s"] = time.time() - t
        self.timing["total_load_s"] = time.time() - t_start
        self.audit = audit_params(model)
        uv_bytes = sum(m.uv_U.numel() * 4 + m.uv_V.numel() * 4
                       for m in self.packed_modules.values()
                       if isinstance(m, PackedLinear) and m.uv_U is not None)
        self.resident["uv_effective_fp32_bytes_none"] = uv_bytes
        self.resident["total_resident_weight_bytes_none"] = (
            self.resident["codes_bytes"] + self.resident["scales_bytes"]
            + self.resident["protected_bytes"] + uv_bytes)
        log("direct loaded", self.timing, "resident", self.resident,
            "audit_total_param_bytes", self.audit["total_param_bytes"],
            "audit_total_buffer_bytes", self.audit["total_buffer_bytes"])

    def _replace(self, module_path, new_mod):
        parts = module_path.split(".")
        parent = self.model
        for part in parts[:-1]:
            parent = getattr(parent, part) if not part.isdigit() else parent[int(part)]
        last = parts[-1]
        if last.isdigit():
            parent[int(last)] = new_mod
        else:
            setattr(parent, last, new_mod)

    def switch(self, cassette, alpha=None):
        if cassette != "none" and cassette not in CASSETTES:
            raise ValueError(cassette)
        if cassette == "none":
            alpha = 0.0
        elif alpha is None:
            alpha = float(DEFAULT_ALPHA[cassette])
        alpha = float(alpha)
        t = time.time()
        for unit in self.targets:
            Ug, Vg = self.general[unit]
            if cassette == "none":
                U, V = Ug, Vg
            else:
                Us, Vs = self.specialists[cassette][unit]
                U = np.concatenate([(1 - alpha) * Ug, alpha * Us], axis=1)
                V = np.concatenate([Vg, Vs], axis=1)
            mod = self.packed_modules[unit]
            mod.uv_U = torch.from_numpy(np.ascontiguousarray(U)).to(DEV)
            mod.uv_V = torch.from_numpy(np.ascontiguousarray(V)).to(DEV)
        torch.cuda.synchronize(DEV)
        self.cassette = cassette
        self.alpha = alpha
        return time.time() - t


