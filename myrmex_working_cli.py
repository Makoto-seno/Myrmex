#!/usr/bin/env python3
# Myrmex v0.1 modification: resolve package and CUDA device portably.
"""Myrmex working-model CLI (R20.2, permanent RoPE correction).

R20.2 change vs the R19 CLI (separate version; R19 file preserved):
the meta-device `from_config` + `to_empty` construction materialises
every non-persistent buffer as uninitialised/zero, and the pack holds
no entry for them, so the R19 CLI ran with all-zero rotary inv_freq
(identity RoPE). This version explicitly re-initialises ALL
non-persistent buffers right after `to_empty` (text + vision rotary
inv_freq / original_inv_freq, recomputed from config via the rotary
module's own rope-init function), refuses to start if an unknown
non-persistent buffer appears, and asserts at startup that the text
rotary frequencies are finite and match the reference configuration
(head_dim 256, rotary dim 64, rope_theta 10,000,000,
partial_rotary_factor 0.25, mrope_section [11, 11, 10]).


Single CLI over a self-contained package:
  shared_base.pack          restored shared base (INT3/INT4 units
                                    + protected tensors + config)
  general.myrmexuv          general correction (always applied)
  specialist_<name>.myrmexuv  4 specialist cassettes
  config.json, tokenizer files

Effective weight on the 35 UV target units:
  W = W_base + U_g V_g^T + alpha * (U_s V_s^T - U_g V_g^T)
cassette "none" = general correction only (alpha term absent).
Default alpha per cassette is the R17 calibration-selected / R18 frozen
value; --strength overrides it explicitly.

Every switch recomputes the 35 target units from the cached restored
base (no difference accumulation, reversible) and invalidates the KV
cache: the next generation always re-prefills the full prompt and no
past_key_values object is ever reused across a switch or a turn.
Uses the first visible CUDA device. Local files only.
"""
import argparse
import hashlib
import json
import os
import resource
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

DEV = "cuda:0"
RANK = 16
CASSETTES = ["general", "novel", "dialogue", "code"]
DEFAULT_ALPHA = {"general": 0.25, "novel": 0.5, "dialogue": 0.25,
                 "code": 0.25}

# Reference RoPE configuration of the packaged model (Qwen3.5-2B-Base
# local config). Startup fails loudly if the package config drifts.
EXPECTED_TEXT_ROPE = dict(head_dim=256, rotary_dim=64,
                          rope_theta=10_000_000,
                          partial_rotary_factor=0.25,
                          mrope_section=[11, 11, 10],
                          inv_freq_len=32)


def _rope_init_fn(module):
    """The rotary module's own inv_freq constructor, by rope_type."""
    rope_type = getattr(module, "rope_type", None)
    for cand in (f"compute_{rope_type}_rope_parameters",
                 "compute_default_rope_parameters"):
        fn = getattr(module, cand, None)
        if callable(fn):
            return fn
    return None


def initialize_non_persistent_buffers(model):
    """Re-initialise every non-persistent buffer after to_empty().

    Meta construction + to_empty leaves non-persistent buffers
    uninitialised (observed all-zero); they are in no checkpoint/pack,
    so nothing else ever writes them. Rotary inv_freq buffers are
    recomputed from config with the module's own rope-init function.
    Any other non-persistent buffer is a hard startup error rather
    than a silent zero (permanent guard against this defect class).
    Returns a report list for the load summary.
    """
    report = []
    for name, module in model.named_modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set",
                                 set())
        rope_fn = _rope_init_fn(module)
        computed = None
        for bname in list(module._buffers):
            if bname not in non_persistent:
                continue
            full = f"{name}.{bname}" if name else bname
            old = module._buffers[bname]
            if bname in ("inv_freq", "original_inv_freq") \
                    and rope_fn is not None:
                if computed is None:
                    computed, scaling = rope_fn(module.config,
                                                device=DEV)
                    module.attention_scaling = scaling
                new = computed.clone() if bname == "original_inv_freq" \
                    else computed
                assert old is None or tuple(old.shape) == tuple(new.shape), \
                    (full, None if old is None else tuple(old.shape),
                     tuple(new.shape))
                module._buffers[bname] = new
                report.append(dict(
                    name=full, action="recomputed_from_config",
                    shape=list(new.shape), dtype=str(new.dtype),
                    finite=bool(torch.isfinite(new.float()).all()),
                    all_zero=bool((new == 0).all()),
                    first=float(new.reshape(-1)[0])))
            elif old is None:
                report.append(dict(name=full, action="none_buffer_kept"))
            else:
                raise RuntimeError(
                    f"unknown non-persistent buffer {full} "
                    f"({type(module).__name__}, shape "
                    f"{tuple(old.shape)}): refusing to start with an "
                    f"uninitialised buffer after to_empty; add an "
                    f"explicit initialiser for it")
    assert report, "no non-persistent buffers found; expected rotary"
    for r in report:
        if r["action"] == "recomputed_from_config":
            assert r["finite"] and not r["all_zero"], r
    return report


def assert_rotary_correct(model, config):
    """Startup assertion: finite, correctly configured rotary freqs."""
    text_cfg = config.text_config
    rp = text_cfg.rope_parameters
    assert text_cfg.head_dim == EXPECTED_TEXT_ROPE["head_dim"], \
        text_cfg.head_dim
    assert rp["rope_theta"] == EXPECTED_TEXT_ROPE["rope_theta"], rp
    assert rp["partial_rotary_factor"] == \
        EXPECTED_TEXT_ROPE["partial_rotary_factor"], rp
    assert list(rp["mrope_section"]) == \
        EXPECTED_TEXT_ROPE["mrope_section"], rp
    rotary_dim = int(text_cfg.head_dim * rp["partial_rotary_factor"])
    assert rotary_dim == EXPECTED_TEXT_ROPE["rotary_dim"], rotary_dim

    rotary = model.model.language_model.rotary_emb
    assert list(rotary.mrope_section) == \
        EXPECTED_TEXT_ROPE["mrope_section"], rotary.mrope_section
    inv = rotary.inv_freq.detach().float()
    orig = rotary.original_inv_freq.detach().float()
    assert inv.numel() == EXPECTED_TEXT_ROPE["inv_freq_len"], inv.numel()
    assert bool(torch.isfinite(inv).all()), "inv_freq not finite"
    assert not bool((inv == 0).all()), "inv_freq all zero (identity RoPE)"
    assert float((inv - orig).abs().max()) == 0.0
    # analytic reference, same formula as compute_default_rope_parameters:
    # inv_freq = 1 / (theta ** (arange(0, rotary_dim, 2) / rotary_dim))
    ref = 1.0 / (float(rp["rope_theta"]) ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    max_diff = float((inv.cpu() - ref).abs().max())
    # tolerance only for float32 pow rounding across devices (~1e-13
    # observed); a zero/wrong-theta buffer differs by orders more
    assert max_diff < 1e-6, f"inv_freq vs analytic max diff {max_diff}"
    assert float(inv[0]) == 1.0
    assert bool((inv[1:] < inv[:-1]).all()), "inv_freq not decreasing"
    # every non-persistent buffer in the whole model: finite, non-zero
    checked = []
    for name, module in model.named_modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set",
                                 set())
        for bname, buf in module._buffers.items():
            if bname not in non_persistent or buf is None:
                continue
            f = buf.detach().float()
            assert bool(torch.isfinite(f).all()), f"{name}.{bname}"
            assert not bool((f == 0).all()), f"{name}.{bname} all zero"
            checked.append(f"{name}.{bname}" if name else bname)
    return dict(head_dim=text_cfg.head_dim, rotary_dim=rotary_dim,
                rope_theta=rp["rope_theta"],
                partial_rotary_factor=rp["partial_rotary_factor"],
                mrope_section=list(rp["mrope_section"]),
                inv_freq_len=int(inv.numel()),
                inv_freq_first8=inv[:8].cpu().tolist(),
                inv_freq_max_abs_diff_vs_analytic=max_diff,
                attention_scaling=float(rotary.attention_scaling),
                non_persistent_buffers_checked=checked)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------- dequantisation (identical math to R10/R10.5 recon) ----------
def _unpack_codes3(raw, count):
    need = ((count + 7) // 8) * 3
    buf = np.frombuffer(raw + b"\0" * max(0, need - len(raw)),
                        "u1")[:need].reshape(-1, 3).astype(np.uint16)
    g = np.empty((len(buf), 8), np.uint16)
    g[:, 0] = buf[:, 0] & 7
    g[:, 1] = (buf[:, 0] >> 3) & 7
    g[:, 2] = ((buf[:, 0] >> 6) | (buf[:, 1] << 2)) & 7
    g[:, 3] = (buf[:, 1] >> 1) & 7
    g[:, 4] = (buf[:, 1] >> 4) & 7
    g[:, 5] = ((buf[:, 1] >> 7) | (buf[:, 2] << 1)) & 7
    g[:, 6] = (buf[:, 2] >> 2) & 7
    g[:, 7] = (buf[:, 2] >> 5) & 7
    u = g.reshape(-1)[:count].astype(np.int16)
    return np.where(u >= 4, u - 8, u).astype(np.int8)


def int3_recon_gpu(payload, m, n):
    cb = (m * n * 3 + 7) // 8
    codes = _unpack_codes3(payload[:cb], m * n).reshape(m, n)
    scales = np.frombuffer(payload[cb:], "<f2").reshape(m, n // 128)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=DEV)
    rows = max(1, int(16_000_000 // max(n, 1)))
    for r0 in range(0, m, rows):
        r1 = min(m, r0 + rows)
        c = torch.from_numpy(
            codes[r0:r1].reshape(r1 - r0, n // 128, 128)
            .astype("f")).to(DEV)
        s = torch.from_numpy(
            scales[r0:r1].astype("f").reshape(r1 - r0, n // 128, 1)
        ).to(DEV)
        out[r0:r1] = (c * s).reshape(r1 - r0, n).to(torch.bfloat16)
        del c, s
    return out


def int4_recon_gpu(payload, m, n):
    ncode = m * n
    nscale = m * (n // 128)
    raw = np.frombuffer(payload[:ncode // 2], "u1")
    codes = np.empty(ncode, dtype=np.int8)
    codes[0::2] = (raw & 15).astype(np.int8)
    codes[1::2] = (raw >> 4).astype(np.int8)
    codes = np.where(codes >= 8, codes - 16, codes)
    scales = np.frombuffer(
        payload[ncode // 2:ncode // 2 + nscale * 2], "<f2").astype("f")
    ct = torch.from_numpy(
        codes.reshape(m, n // 128, 128).astype("f")).to(DEV)
    st = torch.from_numpy(scales.reshape(m, n // 128, 1)).to(DEV)
    return (ct * st).reshape(m, n).to(torch.bfloat16)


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
    assert len(out) == 35, len(out)
    return header, out


class WorkingModel:
    def __init__(self, package_dir):
        t_start = time.time()
        self.timing = {}
        pkg = Path(package_dir)
        self.pkg = pkg
        assert torch.cuda.is_available()
        torch.cuda.set_device(int(DEV.split(":")[1]))
        torch.cuda.reset_peak_memory_stats(DEV)
        manifest = json.loads((pkg / "package.json").read_text())
        self.manifest = manifest
        self.default_alpha = manifest.get("default_alpha", DEFAULT_ALPHA)

        from transformers import AutoConfig, AutoModelForImageTextToText
        from transformers import AutoTokenizer
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(
            str(pkg), local_files_only=True)
        config = AutoConfig.from_pretrained(str(pkg), local_files_only=True)
        self.timing["tokenizer_config_s"] = time.time() - t

        t = time.time()
        header, blobs = read_pack(pkg / "shared_base.pack")
        self.timing["pack_read_verify_s"] = time.time() - t

        t = time.time()
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(
                config, dtype=torch.bfloat16)
        model = model.to_empty(device=DEV)
        self.model = model
        # R20.2: to_empty materialises non-persistent buffers as
        # uninitialised/zero and the pack never writes them; explicitly
        # re-initialise all of them and assert rotary correctness
        # before any weight install or generation.
        self.buffer_init_report = initialize_non_persistent_buffers(model)
        self.rotary_assertion = assert_rotary_correct(model, config)
        self.timing["model_construct_s"] = time.time() - t

        # map tensor name -> (module, attr); embed is tied to lm_head
        self._param_owner = {}
        for name, module in model.named_modules():
            for pname in list(module._parameters):
                full = f"{name}.{pname}" if name else pname
                self._param_owner[full] = (module, pname, "_parameters")
            for bname in list(module._buffers):
                full = f"{name}.{bname}" if name else bname
                self._param_owner[full] = (module, bname, "_buffers")

        t = time.time()
        self.unit_tensor = {}   # unit id -> tensor name
        self.base_cache = {}    # unit id -> CPU BF16 restored base (UV units)
        uv_header, self.general = read_uv(pkg / "general.myrmexuv")
        self.targets = sorted(self.general.keys())
        self.specialists = {}
        for c in CASSETTES:
            _, self.specialists[c] = read_uv(pkg / f"specialist_{c}.myrmexuv")
            assert sorted(self.specialists[c].keys()) == self.targets
        self.timing["cassette_read_verify_s"] = time.time() - t

        t = time.time()
        installed, missing = 0, []
        for e in header["entries"]:
            if e["kind"] == "config":
                continue
            blob = blobs[e["name"]]
            if e["kind"] == "unit":
                m, n = e["shape"]
                if e["option"] == "int3":
                    w = int3_recon_gpu(blob, m, n)
                elif e["option"] == "int4":
                    w = int4_recon_gpu(blob, m, n)
                elif e["option"] == "orig":
                    arr = np.frombuffer(blob, dtype=np.uint16).copy()
                    w = torch.from_numpy(arr).view(torch.bfloat16) \
                        .reshape(m, n).to(DEV)
                else:
                    raise ValueError(e["option"])
                self.unit_tensor[e["name"]] = e["tensor"]
                if e["name"] in self.general:
                    self.base_cache[e["name"]] = w.detach().to("cpu").clone()
                self._assign(e["tensor"], w)
                installed += 1
            elif e["kind"] == "protected":
                dt = {"BF16": np.uint16, "F32": np.float32,
                      "F16": np.float16}[e["dtype"]]
                arr = np.frombuffer(blob, dtype=dt).copy()
                w = torch.from_numpy(arr)
                if e["dtype"] == "BF16":
                    w = w.view(torch.bfloat16)
                w = w.reshape(e["shape"]).to(DEV)
                self._assign(e["name"], w)
                installed += 1
            torch.cuda.empty_cache()
        del blobs
        # tie lm_head to embed (tie_word_embeddings=true)
        try:
            model.tie_weights()
        except Exception:
            pass
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.timing["base_dequant_install_s"] = time.time() - t
        self.installed_tensors = installed
        assert set(self.base_cache.keys()) == set(self.targets)
        eos = set()
        if self.tok.eos_token_id is not None:
            eos.add(int(self.tok.eos_token_id))
        gc_ = getattr(model, "generation_config", None)
        if gc_ is not None and gc_.eos_token_id is not None:
            e = gc_.eos_token_id
            eos.update(int(x) for x in (e if isinstance(e, list) else [e]))
        self.eos_ids = sorted(eos)
        self.cassette = None
        self.alpha = 0.0
        self.kv = None
        self.kv_cassette = None
        # re-assert after pack install / tie_weights: nothing in the
        # install path may clobber the corrected rotary buffers
        self.rotary_assertion = assert_rotary_correct(model, config)
        t = time.time()
        self.switch("none")
        self.timing["initial_switch_s"] = time.time() - t
        self.timing["total_load_s"] = time.time() - t_start

    def _assign(self, tensor_name, w):
        owner = self._param_owner.get(tensor_name)
        if owner is None:
            raise KeyError(f"no module owns {tensor_name}")
        module, attr, kind = owner
        store = getattr(module, kind)
        old = store[attr]
        if old is not None and tuple(old.shape) != tuple(w.shape):
            raise ValueError(
                f"{tensor_name} shape {tuple(w.shape)} != "
                f"{tuple(old.shape)}")
        if kind == "_parameters":
            store[attr] = torch.nn.Parameter(w, requires_grad=False)
        else:
            store[attr] = w

    def _weight_of(self, unit):
        module, attr, kind = self._param_owner[self.unit_tensor[unit]]
        return getattr(module, kind)[attr]

    def switch(self, cassette, alpha=None):
        """Recompute UV units from cached base; invalidate KV cache."""
        if cassette != "none" and cassette not in CASSETTES:
            raise ValueError(f"unknown cassette {cassette!r}")
        if cassette == "none":
            alpha = 0.0
        elif alpha is None:
            alpha = float(self.default_alpha[cassette])
        alpha = float(alpha)
        t = time.time()
        for unit in self.targets:
            base = self.base_cache[unit].to(DEV)
            Ug, Vg = self.general[unit]
            Ug_t = torch.from_numpy(Ug).to(DEV)
            Vg_t = torch.from_numpy(Vg).to(DEV)
            w = base.float() + Ug_t @ Vg_t.T
            if cassette != "none" and alpha != 0.0:
                Us, Vs = self.specialists[cassette][unit]
                w = w + alpha * (torch.from_numpy(Us).to(DEV)
                                 @ torch.from_numpy(Vs).to(DEV).T
                                 - Ug_t @ Vg_t.T)
            self._weight_of(unit).data = w.to(torch.bfloat16)
        torch.cuda.synchronize(DEV)
        torch.cuda.empty_cache()
        self.cassette = cassette
        self.alpha = alpha
        self.kv = None            # KV invalidation on every switch
        self.kv_cassette = None
        return time.time() - t

    def logits(self, ids):
        x = torch.tensor([ids], device=DEV)
        with torch.no_grad():
            out = self.model(input_ids=x, use_cache=False)
        lg = out.logits[0].float()
        assert bool(torch.isfinite(lg).all().item())
        return lg

    def generate(self, prompt, max_new=128, seed=42, temp=0.0, top_p=0.95):
        """Fresh prefill every call; KV only within this generation."""
        assert self.kv is None, "stale KV present at generation start"
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        gen = torch.Generator(device=DEV)
        gen.manual_seed(int(seed))
        x = torch.tensor([ids], device=DEV)
        torch.cuda.synchronize(DEV)
        t0 = time.time()
        with torch.no_grad():
            out = self.model(input_ids=x, use_cache=True)
        torch.cuda.synchronize(DEV)
        t_prefill = time.time() - t0
        past = out.past_key_values
        self.kv = past
        self.kv_cassette = (self.cassette, self.alpha)
        next_logits = out.logits[0, -1].float()
        generated = []
        t_decode0 = time.time()
        for _ in range(max_new):
            if temp and temp > 0:
                probs = torch.softmax(next_logits / temp, dim=-1)
                if top_p and top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sp, dim=0)
                    keep = cum - sp <= top_p
                    sp = torch.where(keep, sp, torch.zeros_like(sp))
                    sp = sp / sp.sum()
                    pick = torch.multinomial(sp, 1, generator=gen)
                    tok_id = int(si[pick].item())
                else:
                    tok_id = int(torch.multinomial(
                        probs, 1, generator=gen).item())
            else:
                tok_id = int(torch.argmax(next_logits).item())
            generated.append(tok_id)
            if tok_id in self.eos_ids:
                break
            step_in = torch.tensor([[tok_id]], device=DEV)
            with torch.no_grad():
                out = self.model(input_ids=step_in,
                                 past_key_values=past, use_cache=True)
            past = out.past_key_values
            self.kv = past
            next_logits = out.logits[0, -1].float()
        torch.cuda.synchronize(DEV)
        t_decode = time.time() - t_decode0
        n = len(generated)
        text_ids = generated[:-1] if generated and \
            generated[-1] in self.eos_ids else generated
        result = dict(
            cassette=self.cassette, alpha=self.alpha,
            prompt_tokens=len(ids), prefill_tokens=len(ids),
            generated_tokens=n,
            generated_ids=generated,
            text=self.tok.decode(text_ids, skip_special_tokens=True),
            terminated=bool(generated and generated[-1] in self.eos_ids),
            prefill_s=t_prefill,
            prefill_tps=(len(ids) / t_prefill if t_prefill > 0 else None),
            decode_s=t_decode,
            decode_tps=(max(n - 1, 0) / t_decode if t_decode > 0 else None),
            total_s=t_prefill + t_decode,
            kv_invalidated_before=True,
        )
        # KV is dropped at end of turn: never reused across turns/switches
        self.kv = None
        self.kv_cassette = None
        del past, out
        torch.cuda.empty_cache()
        return result

    def memory(self):
        return dict(
            peak_vram_allocated_gib=torch.cuda.max_memory_allocated(DEV)
            / 2**30,
            peak_vram_reserved_gib=torch.cuda.max_memory_reserved(DEV)
            / 2**30,
            current_vram_allocated_gib=torch.cuda.memory_allocated(DEV)
            / 2**30,
            peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF)
            .ru_maxrss / 2**20,
        )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Myrmex working model: shared base + general "
                    "correction + explicit specialist cassette")
    ap.add_argument("--package", default=os.environ.get("MYRMEX_PACKAGE", str(Path(__file__).resolve().parent)))
    ap.add_argument("--cassette", default="none",
                    choices=["none"] + CASSETTES,
                    help="specialist cassette (none = general only)")
    ap.add_argument("--strength", type=float, default=None,
                    help="alpha; default = per-cassette frozen value")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.0,
                    help="0 = greedy (reproducible)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--interactive", action="store_true",
                    help="REPL; /cassette NAME [ALPHA], /strength A, "
                         "/quit. Switch invalidates KV.")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    wm = WorkingModel(args.package)
    switch_s = wm.switch(args.cassette, args.strength)
    records = []
    if args.interactive:
        print(f"cassette={wm.cassette} alpha={wm.alpha} "
              f"load_s={wm.timing['total_load_s']:.2f}", flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if line == "/quit":
                break
            if line.startswith("/cassette"):
                parts = line.split()
                name = parts[1] if len(parts) > 1 else "none"
                alpha = float(parts[2]) if len(parts) > 2 else None
                s = wm.switch(name, alpha)
                print(f"switched cassette={wm.cassette} alpha={wm.alpha} "
                      f"switch_s={s:.3f} kv_invalidated=True", flush=True)
                records.append(dict(event="switch", cassette=wm.cassette,
                                    alpha=wm.alpha, switch_s=s))
                continue
            if line.startswith("/strength"):
                alpha = float(line.split()[1])
                s = wm.switch(wm.cassette, alpha)
                print(f"strength alpha={wm.alpha} switch_s={s:.3f} "
                      f"kv_invalidated=True", flush=True)
                records.append(dict(event="switch", cassette=wm.cassette,
                                    alpha=wm.alpha, switch_s=s))
                continue
            r = wm.generate(line, max_new=args.max_new, seed=args.seed,
                            temp=args.temp, top_p=args.top_p)
            print(r["text"], flush=True)
            records.append(r)
    else:
        if not args.prompt:
            ap.error("--prompt is required unless --interactive")
        r = wm.generate(args.prompt, max_new=args.max_new, seed=args.seed,
                        temp=args.temp, top_p=args.top_p)
        print(r["text"])
        records.append(r)
    summary = dict(load_timing=wm.timing, switch_s=switch_s,
                   buffer_init_report=wm.buffer_init_report,
                   rotary_assertion=wm.rotary_assertion,
                   memory=wm.memory(), records=records,
                   wall_s=time.time() - t0, pid=os.getpid())
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
