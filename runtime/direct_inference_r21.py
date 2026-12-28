"""R21 CUDA Graph comparison. Adapted to use local modules and first visible CUDA device."""
import argparse, hashlib, importlib.util, json, os, resource, subprocess
import sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = Path(os.environ.get("MYRMEX_RESULTS", Path.cwd() / "myrmex-results")).resolve()
DEV = "cuda:0"
JST = timezone(timedelta(hours=9))
DEADLINE_S = 6 * 3600
SUFFIX = ""

def now_jst(): return datetime.now(JST).isoformat(timespec="seconds")
def log(*a): print(now_jst(), *a, flush=True)
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

import numpy as np
import torch
import torch.nn as nn
import triton
import triton.language as tl

r20 = load_mod("r20", HERE / "direct_inference_r20.py")

# ---------------- safety ----------------
def gpu_state():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,temperature.gpu,memory.used",
         "--format=csv,noheader,nounits"], text=True)
    gpus = {}
    for line in out.strip().splitlines():
        idx, uuid, temp, mem = [s.strip() for s in line.split(",")]
        gpus[int(idx)] = dict(uuid=uuid, temp_c=int(temp), mem_used_mib=int(mem))
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
         "--format=csv,noheader,nounits"], text=True)
    apps = []
    for line in out.strip().splitlines():
        if line.strip():
            uuid, pid, mem, name = [s.strip() for s in line.split(",", 3)]
            apps.append(dict(uuid=uuid, pid=int(pid), mem_mib=int(mem), name=name))
    # CUDA ordinals can differ from nvidia-smi indices.
    uid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    selected = [g for g in gpus.values() if g["uuid"].lower() == "gpu-" + uid]
    if len(selected) != 1:
        raise RuntimeError("Cannot match visible CUDA device to nvidia-smi")
    return selected[0], apps

def preflight():
    gpus, apps = gpu_state()
    other = [a for a in apps if a["uuid"] == gpus["uuid"] and a["pid"] != os.getpid()]
    other_mib = sum(a["mem_mib"] for a in other)
    free = os.statvfs(DEST); free_b = free.f_bavail * free.f_frsize
    state = dict(gpu=gpus, gpu_other_apps=other, gpu_other_mib=other_mib,
                 nvme_free_bytes=free_b)
    log("preflight", json.dumps(state))
    if other_mib > 4 * 1024: raise RuntimeError(f"GPU other {other_mib}MiB > 4GiB")
    if gpus["temp_c"] >= 82: raise RuntimeError(f"GPU temp {gpus['temp_c']}C >= 82C")
    if free_b < 30e9: raise RuntimeError(f"NVMe free {free_b} < 30GB")
    return state

def check_limits(stage):
    gpus, _ = gpu_state()
    free = os.statvfs(DEST); free_b = free.f_bavail * free.f_frsize
    log(f"limits[{stage}] gpu_temp={gpus['temp_c']}C "
        f"gpu_mem={gpus['mem_used_mib']}MiB nvme_free_gb={free_b/1e9:.1f}")
    if gpus["temp_c"] >= 82: raise RuntimeError(f"GPU temp >=82C at {stage}")
    if free_b < 30e9: raise RuntimeError(f"NVMe free <30GB at {stage}")
    return dict(gpu_temp_c=gpus["temp_c"], nvme_free_bytes=free_b)

# ---------------- kernels ----------------
@triton.jit
def _gemv_kernel(x_ptr, codes_ptr, scales_ptr, y_ptr, N, K,
                 BLOCK_N: tl.constexpr, BITS: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    if BITS == 4:
        acc_lo = tl.zeros((BLOCK_N, 64), tl.float32)
        acc_hi = tl.zeros((BLOCK_N, 64), tl.float32)
        offs_b = tl.arange(0, 64)
        for k0 in range(0, K, 128):
            scale = tl.load(scales_ptr + offs_n * (K // 128) + (k0 // 128),
                            mask=mask_n, other=0.0).to(tl.float32)
            b = tl.load(codes_ptr + offs_n[:, None] * (K // 2) + (k0 // 2)
                        + offs_b[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
            lo = b & 15; hi = (b >> 4) & 15
            lo = tl.where(lo >= 8, lo - 16, lo)
            hi = tl.where(hi >= 8, hi - 16, hi)
            w_lo = (lo.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32)
            w_hi = (hi.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32)
            x_e = tl.load(x_ptr + k0 + offs_b * 2).to(tl.float32)
            x_o = tl.load(x_ptr + k0 + offs_b * 2 + 1).to(tl.float32)
            acc_lo += w_lo * x_e[None, :]
            acc_hi += w_hi * x_o[None, :]
        acc = tl.sum(acc_lo, axis=1) + tl.sum(acc_hi, axis=1)
    else:
        acc0 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc1 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc2 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc3 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc4 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc5 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc6 = tl.zeros((BLOCK_N, 16), tl.float32)
        acc7 = tl.zeros((BLOCK_N, 16), tl.float32)
        offs_g = tl.arange(0, 16)
        for k0 in range(0, K, 128):
            scale = tl.load(scales_ptr + offs_n * (K // 128) + (k0 // 128),
                            mask=mask_n, other=0.0).to(tl.float32)
            base = (codes_ptr + offs_n[:, None] * ((K // 8) * 3)
                    + ((k0 // 8) * 3) + offs_g[None, :] * 3)
            b0 = tl.load(base, mask=mask_n[:, None], other=0).to(tl.int32)
            b1 = tl.load(base + 1, mask=mask_n[:, None], other=0).to(tl.int32)
            b2 = tl.load(base + 2, mask=mask_n[:, None], other=0).to(tl.int32)
            word = b0 | (b1 << 8) | (b2 << 16)
            c = (word >> 0) & 7; c = tl.where(c >= 4, c - 8, c)
            acc0 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 0).to(tl.float32)[None, :]
            c = (word >> 3) & 7; c = tl.where(c >= 4, c - 8, c)
            acc1 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 1).to(tl.float32)[None, :]
            c = (word >> 6) & 7; c = tl.where(c >= 4, c - 8, c)
            acc2 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 2).to(tl.float32)[None, :]
            c = (word >> 9) & 7; c = tl.where(c >= 4, c - 8, c)
            acc3 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 3).to(tl.float32)[None, :]
            c = (word >> 12) & 7; c = tl.where(c >= 4, c - 8, c)
            acc4 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 4).to(tl.float32)[None, :]
            c = (word >> 15) & 7; c = tl.where(c >= 4, c - 8, c)
            acc5 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 5).to(tl.float32)[None, :]
            c = (word >> 18) & 7; c = tl.where(c >= 4, c - 8, c)
            acc6 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 6).to(tl.float32)[None, :]
            c = (word >> 21) & 7; c = tl.where(c >= 4, c - 8, c)
            acc7 += (c.to(tl.float32) * scale[:, None]).to(tl.bfloat16).to(tl.float32) \
                * tl.load(x_ptr + k0 + offs_g * 8 + 7).to(tl.float32)[None, :]
        acc = (tl.sum(acc0, 1) + tl.sum(acc1, 1) + tl.sum(acc2, 1) + tl.sum(acc3, 1)
               + tl.sum(acc4, 1) + tl.sum(acc5, 1) + tl.sum(acc6, 1) + tl.sum(acc7, 1))
    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)

@triton.jit
def _uv_fused_kernel(x_ptr, v_ptr, u_ptr, y_ptr, M, N, K, R, sxm, sym,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_R: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, BLOCK_R)
    mask_m = offs_m < M; mask_n = offs_n < N; mask_r = offs_r < R
    h = tl.zeros((BLOCK_M, BLOCK_R), tl.float32)
    for k0 in range(0, K, 64):
        offs_k = k0 + tl.arange(0, 64)
        x = tl.load(x_ptr + offs_m[:, None] * sxm + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs_k[:, None] * R + offs_r[None, :],
                    mask=mask_r[None, :], other=0.0)
        h += tl.dot(x, v)
    u = tl.load(u_ptr + offs_n[:, None] * R + offs_r[None, :],
                mask=mask_n[:, None] & mask_r[None, :], other=0.0)
    delta = tl.dot(h, tl.trans(u))
    y = tl.load(y_ptr + offs_m[:, None] * sym + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_m[:, None] * sym + offs_n[None, :],
             (y + delta).to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

@triton.jit
def _uv_h_kernel(x_ptr, v_ptr, h_ptr, M, K, R, sxm,
                 BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, BLOCK_R)
    mask_m = offs_m < M; mask_r = offs_r < R
    h = tl.zeros((BLOCK_M, BLOCK_R), tl.float32)
    for k0 in range(0, K, 64):
        offs_k = k0 + tl.arange(0, 64)
        x = tl.load(x_ptr + offs_m[:, None] * sxm + offs_k[None, :],
                    mask=mask_m[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs_k[:, None] * R + offs_r[None, :],
                    mask=mask_r[None, :], other=0.0)
        h += tl.dot(x, v)
    tl.store(h_ptr + offs_m[:, None] * R + offs_r[None, :], h,
             mask=mask_m[:, None] & mask_r[None, :])

@triton.jit
def _uv_delta_kernel(h_ptr, u_ptr, y_ptr, M, N, R, sym,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_R: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, BLOCK_R)
    mask_m = offs_m < M; mask_n = offs_n < N; mask_r = offs_r < R
    h = tl.load(h_ptr + offs_m[:, None] * R + offs_r[None, :],
                mask=mask_m[:, None] & mask_r[None, :], other=0.0)
    u = tl.load(u_ptr + offs_n[:, None] * R + offs_r[None, :],
                mask=mask_n[:, None] & mask_r[None, :], other=0.0)
    delta = tl.dot(h, tl.trans(u))
    y = tl.load(y_ptr + offs_m[:, None] * sym + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_m[:, None] * sym + offs_n[None, :],
             (y + delta).to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])

# ---------------- direct compiled launch ----------------
class Launcher:
    """Cache CompiledKernel per key; launch via compiled.run directly.
    Falls back to the normal JIT launch when a tensor pointer is not
    16-byte aligned (compiled kernel was specialized on alignment)."""
    def __init__(self):
        self.cache = {}
    def launch(self, jit_fn, grid, args, constexprs, num_warps, num_stages, key):
        # args: tuple of runtime args (tensors/ints) in signature order
        # constexprs: tuple of (name, value) in signature order, after args
        aligned = all((not torch.is_tensor(a)) or a.data_ptr() % 16 == 0
                      for a in args)
        if aligned:
            compiled = self.cache.get(key)
            if compiled is not None:
                g0 = grid[0]; g1 = grid[1] if len(grid) > 1 else 1
                compiled.run(g0, g1, 1, torch.cuda.current_stream().cuda_stream,
                             compiled.function, compiled.packed_metadata,
                             None, None, None,
                             *args, *[v for _, v in constexprs])
                return
        kwargs = dict(constexprs)
        compiled = jit_fn[grid](*args, **kwargs,
                                num_warps=num_warps, num_stages=num_stages)
        if aligned and compiled is not None:
            self.cache[key] = compiled

# config tables from micro sweeps (graph-timed GEMV, M=270 prefill sweep)
GEMV_CFG = {  # (bits, N, K) -> (block_n, warps) or None = use base dot kernel
    (3, 16, 2048): (16, 8), (4, 16, 2048): (16, 8),
    (3, 512, 2048): (16, 8), (4, 512, 2048): (16, 8),
    (3, 2048, 2048): (16, 8), (4, 2048, 2048): (16, 8),
    (3, 2048, 6144): (16, 4), (4, 2048, 6144): (16, 4),
    (3, 4096, 2048): (32, 4), (4, 4096, 2048): None,
    (3, 6144, 2048): (16, 4), (4, 6144, 2048): None,
    (3, 248320, 2048): (32, 4),
}
PREFILL_CFG = {  # streaming all-units measurement: base bm64/bn64 best;
    # isolated single-unit sweep (L2 reuse) misleadingly favoured bm32/bn32
    (bits, N, K): (64, 64, 4, 2)
    for bits in (3, 4)
    for (N, K) in [(16, 2048), (512, 2048), (2048, 2048), (2048, 6144),
                   (4096, 2048), (6144, 2048), (248320, 2048)]
}

class OptPackedLinear(nn.Module):
    def __init__(self, codes, scales, bits, unit_name):
        super().__init__()
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.register_buffer("uv_U", None, persistent=False)
        self.register_buffer("uv_V", None, persistent=False)
        self.bits = bits
        self.unit_name = unit_name
        self.N = scales.shape[0]
        self.K = scales.shape[1] * 128
        self.out_features = self.N
        self.in_features = self.K
        self.bias = None
        self.launcher = Launcher()

    def forward(self, x):
        shape = x.shape
        K, N, bits = self.K, self.N, self.bits
        x2 = x.reshape(-1, K)
        M = x2.shape[0]
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
        codes, scales = self.codes, self.scales
        if M == 1:
            cfg = GEMV_CFG.get((bits, N, K), (16, 4))
            if cfg is not None:
                bn, warps = cfg
                self.launcher.launch(
                    _gemv_kernel, (triton.cdiv(N, bn),),
                    (x2, codes, scales, y, N, K),
                    (("BLOCK_N", bn), ("BITS", bits)), warps, 2,
                    ("gemv", bits, N, K, bn, warps))
            else:
                self.launcher.launch(
                    r20._packed_mm_kernel, (1, triton.cdiv(N, 64)),
                    (x2, codes, scales, y, 1, N, K, K, N),
                    (("BLOCK_M", 16), ("BLOCK_N", 64), ("BITS", bits)), 4, 2,
                    ("base1", bits, N, K))
        else:
            if M <= 16:
                bm, bn, warps, stages = 16, 64, 4, 2
            else:
                bm, bn, warps, stages = PREFILL_CFG.get(
                    (bits, N, K), (32, 32 if bits == 3 else 64, 4, 2))
                if M >= 1024:
                    bm = max(bm, 64)
            grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
            mclass = 1 if M == 1 else (16 if M % 16 == 0 else 0)
            self.launcher.launch(
                r20._packed_mm_kernel, grid,
                (x2, codes, scales, y, M, N, K, x2.stride(0), N),
                (("BLOCK_M", bm), ("BLOCK_N", bn), ("BITS", bits)),
                warps, stages,
                ("base", bits, N, K, bm, bn, warps, stages, mclass,
                 x2.stride(0) % 16 == 0))
        U = self.uv_U
        if U is not None:
            V = self.uv_V
            R = U.shape[1]
            if M <= 16:
                bm = 16
                bn_uv = 256  # fewer h recomputations (micro3: 38->17.5us gate)
                grid = (1, triton.cdiv(N, bn_uv))
                self.launcher.launch(
                    _uv_fused_kernel, grid,
                    (x2, V, U, y, M, N, K, R, x2.stride(0), N),
                    (("BLOCK_M", bm), ("BLOCK_N", bn_uv), ("BLOCK_R", 32)),
                    4, 2, ("uvf", N, K, R, 1 if M == 1 else 0))
            else:
                bm = 64
                h = torch.empty((M, R), dtype=torch.float32, device=x2.device)
                self.launcher.launch(
                    _uv_h_kernel, (triton.cdiv(M, bm),),
                    (x2, V, h, M, K, R, x2.stride(0)),
                    (("BLOCK_M", bm), ("BLOCK_R", 32)), 4, 2,
                    ("uvh", K, R, 16 if M % 16 == 0 else 0))
                self.launcher.launch(
                    _uv_delta_kernel,
                    (triton.cdiv(M, bm), triton.cdiv(N, 64)),
                    (h, U, y, M, N, R, N),
                    (("BLOCK_M", bm), ("BLOCK_N", 64), ("BLOCK_R", 32)),
                    4, 2, ("uvd", N, R, 16 if M % 16 == 0 else 0))
        return y.reshape(*shape[:-1], N)

    __call__ = forward

def build_direct(optimized):
    dm = r20.DirectModel()
    if optimized:
        header, _blobs = r20.read_pack(r20.PKG / "shared_base.pack")
        paths = {}
        for e in header["entries"]:
            if e["kind"] == "unit" and e["name"] != "embed":
                paths[e["name"]] = e["tensor"][:-len(".weight")]
        paths["lm_head"] = "lm_head"
        for name, mod in list(dm.packed_modules.items()):
            if name == "embed":
                continue
            opt = OptPackedLinear(mod.codes, mod.scales, mod.bits, name)
            opt.eval()
            dm._replace(paths[name], opt)
            dm.packed_modules[name] = opt
        log("optimized modules installed", len(paths))
    dm.switch("novel")
    return dm

# ---------------- evaluation / perf ----------------
def forward_logits(model, ids):
    x = torch.tensor([ids], device=DEV)
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=False)
    return out.logits[0].float()

def greedy(model, ids, max_new=128):
    """Same protocol as R20 greedy_generate but inference_mode."""
    x = torch.tensor([ids], device=DEV)
    torch.cuda.synchronize(DEV); t0 = time.time()
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=True)
    torch.cuda.synchronize(DEV); t_prefill = time.time() - t0
    past = out.past_key_values
    next_logits = out.logits[0, -1].float()
    generated = []
    t_decode0 = time.time()
    for i in range(max_new):
        tok_id = int(torch.argmax(next_logits).item())
        generated.append(tok_id)
        if i == max_new - 1:
            break
        step_in = torch.tensor([[tok_id]], device=DEV)
        with torch.inference_mode():
            out = model(input_ids=step_in, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_logits = out.logits[0, -1].float()
    torch.cuda.synchronize(DEV); t_decode = time.time() - t_decode0
    del past, out
    return generated, t_prefill, t_decode

def accuracy(model, tok, switch_fn, label):
    result, arrays = {}, {}
    switch_fn("novel")
    prompt_logits, prompt_info = [], []
    for i, prompt in enumerate(r20.PROMPTS):
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        lg = forward_logits(model, ids)[-1]
        prompt_logits.append(lg.cpu().numpy())
        top = torch.topk(lg, 5)
        prompt_info.append(dict(prompt_index=i, tokens=len(ids),
                                top5_ids=[int(v) for v in top.indices],
                                finite=bool(torch.isfinite(lg).all().item())))
    arrays["prompt_logits_novel"] = np.stack(prompt_logits)
    result["prompts"] = prompt_info
    text_info = []
    for name, text in r20.TEXTS:
        ids = tok(text * 4, add_special_tokens=False)["input_ids"][:512]
        lg = forward_logits(model, ids)
        nll_sum, top1 = 0.0, []
        for s in range(0, len(ids) - 1, 64):
            chunk = lg[s:s + 64]
            lp = torch.log_softmax(chunk, dim=-1)
            tgt = torch.tensor(ids[s + 1:s + 65], device=DEV)
            nll_sum += float(-lp[torch.arange(len(tgt), device=DEV), tgt].sum().item())
            top1.extend(int(v) for v in torch.argmax(chunk, dim=-1))
        mean_nll = nll_sum / (len(ids) - 1)
        text_info.append(dict(name=name, tokens=len(ids), mean_nll=mean_nll,
                              ppl=float(np.exp(mean_nll))))
        arrays[f"top1_{name}"] = np.array(top1, dtype=np.int64)
        log(label, "text", name, len(ids), f"nll={mean_nll:.6f}")
        del lg; torch.cuda.empty_cache()
    result["texts"] = text_info
    gen_info = []
    for i, prompt in enumerate(r20.PROMPTS[:2]):
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        gen, t_pre, t_dec = greedy(model, ids, 32)
        arrays[f"gen_ids_{i}"] = np.array(gen, dtype=np.int64)
        gen_info.append(dict(prompt_index=i, generated_ids=gen,
                             text=tok.decode(gen, skip_special_tokens=True)))
    result["generations"] = gen_info
    # switch reversibility
    switch_fn("none")
    ids = tok(r20.PROMPTS[0], add_special_tokens=False)["input_ids"]
    lg_none = forward_logits(model, ids)[-1]
    arrays["prompt0_logits_none"] = lg_none.cpu().numpy()
    switch_fn("novel")
    lg_novel2 = forward_logits(model, ids)[-1]
    arrays["prompt0_logits_novel_repeat"] = lg_novel2.cpu().numpy()
    result["switch_novel_repeat_max_abs"] = float(
        (lg_novel2 - torch.from_numpy(arrays["prompt_logits_novel"][0]).to(DEV))
        .abs().max().item())
    return result, arrays

def perf_eager(model, tok, label):
    perf_ids = tok(r20.PERF_SENTENCE * 20, add_special_tokens=False)["input_ids"][:270]
    assert len(perf_ids) == 270
    for _ in range(2):
        _ = greedy(model, perf_ids, 16)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(DEV)
    runs = []
    for r in range(5):
        gen, t_pre, t_dec = greedy(model, perf_ids, 128)
        runs.append(dict(prefill_s=t_pre, prefill_tps=270 / t_pre,
                         decode_s=t_dec, decode_tps=127 / t_dec,
                         gen_first16=gen[:16], gen_ids=gen))
        log(label, "perf", r, {k: runs[-1][k] for k in
                               ("prefill_tps", "decode_tps")})
        check_limits(f"{label}-perf-{r}")
    peak = torch.cuda.max_memory_allocated(DEV) / 2**30
    # generation prefill: backbone + lm_head on last position only
    x = torch.tensor([perf_ids], device=DEV)
    gen_pre_runs, gen_pre_next = [], None
    for r in range(5):
        torch.cuda.synchronize(DEV); t0 = time.time()
        with torch.inference_mode():
            out = model.model(input_ids=x, use_cache=True)
            logits = model.lm_head(out.last_hidden_state[:, -1:, :])
        torch.cuda.synchronize(DEV)
        gen_pre_runs.append(time.time() - t0)
        gen_pre_next = int(torch.argmax(logits[0, -1]).item())
        del out, logits
    result = dict(
        runs=[{k: v for k, v in r.items() if k != "gen_ids"} for r in runs],
        gen_ids=runs[0]["gen_ids"],
        median=dict(prefill_tps=float(np.median([r["prefill_tps"] for r in runs])),
                    decode_tps=float(np.median([r["decode_tps"] for r in runs])),
                    prefill_s=float(np.median([r["prefill_s"] for r in runs])),
                    decode_s=float(np.median([r["decode_s"] for r in runs]))),
        peak_vram_gib=peak,
        gen_prefill_last_token=dict(
            median_s=float(np.median(gen_pre_runs)),
            median_tps=270 / float(np.median(gen_pre_runs)),
            runs_s=gen_pre_runs, next_token=gen_pre_next,
            matches_full_prefill_next=bool(gen_pre_next == runs[0]["gen_ids"][0])))
    log(label, "perf median", result["median"], "peak_gib", peak,
        "gen_prefill", result["gen_prefill_last_token"])
    return result

def perf_graph(model, tok, label):
    """CUDA-graph decode with StaticCache; ids checked vs eager greedy."""
    from transformers import StaticCache
    perf_ids = tok(r20.PERF_SENTENCE * 20, add_special_tokens=False)["input_ids"][:270]
    x = torch.tensor([perf_ids], device=DEV)
    # dummy cache warmup (compile/autotune paths) on side stream
    cache_dummy = StaticCache(config=model.config, max_cache_len=270 + 256)
    with torch.no_grad():
        o = model(input_ids=x, past_key_values=cache_dummy, use_cache=True)
    d_in = torch.tensor([[int(torch.argmax(o.logits[0, -1]).item())]], device=DEV)
    d_pos = torch.tensor([270], device=DEV)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            with torch.no_grad():
                o = model(input_ids=d_in, past_key_values=cache_dummy,
                          use_cache=True, cache_position=d_pos)
            d_in.copy_(torch.argmax(o.logits[0, -1], keepdim=True).view(1, 1))
            d_pos += 1
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    del cache_dummy, o; torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEV)
    results = {}
    for mode in ["item", "nosync"]:
        cache = StaticCache(config=model.config, max_cache_len=270 + 256)
        with torch.no_grad():
            o = model(input_ids=x, past_key_values=cache, use_cache=True)
        static_in = torch.tensor(
            [[int(torch.argmax(o.logits[0, -1]).item())]], device=DEV)
        static_pos = torch.tensor([270], device=DEV)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad():
                og = model(input_ids=static_in, past_key_values=cache,
                           use_cache=True, cache_position=static_pos)
            static_next = torch.argmax(og.logits[0, -1], keepdim=True).view(1, 1)
        ids = [int(static_in.item())]
        clones = []
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(127):
            g.replay()
            if mode == "item":
                nxt = static_next.clone()
                ids.append(int(nxt.item()))
                static_in.copy_(nxt)
            else:
                clones.append(static_next.clone())
                static_in.copy_(static_next)
            static_pos += 1
        torch.cuda.synchronize(); wall = time.time() - t0
        if mode == "nosync":
            ids += [int(c.item()) for c in clones]
        results[mode] = dict(decode_s=wall, decode_tps=127 / wall,
                             ms_per_step=wall / 127 * 1e3, gen_ids=ids)
        log(label, "graph", mode, results[mode]["decode_tps"], "tok/s")
        del cache, g, og, o; torch.cuda.empty_cache()
    results["peak_vram_gib"] = torch.cuda.max_memory_allocated(DEV) / 2**30
    return results

def profile_summary(model, tok, label):
    from torch.profiler import profile, ProfilerActivity
    perf_ids = tok(r20.PERF_SENTENCE * 20, add_special_tokens=False)["input_ids"][:270]
    x = torch.tensor([perf_ids], device=DEV)
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=True)
    past = out.past_key_values
    nxt = int(torch.argmax(out.logits[0, -1]).item())
    def summarize(prof, steps):
        kern = {}
        for e in prof.events():
            if str(e.device_type) == "DeviceType.CUDA" and e.device_time_total:
                k = kern.setdefault(e.name, dict(name=e.name, count=0, cuda_us=0.0))
                k["count"] += 1; k["cuda_us"] += e.device_time_total
        rows = sorted(kern.values(), key=lambda r: -r["cuda_us"])
        tot = sum(r["cuda_us"] for r in rows)
        return dict(steps=steps, cuda_us_per_step=tot / steps,
                    launches_per_step=sum(r["count"] for r in rows) / steps,
                    top_kernels=rows[:20])
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.inference_mode():
            _ = model(input_ids=x, use_cache=True)
        torch.cuda.synchronize()
    pre = summarize(prof, 1)
    steps = 32
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            step_in = torch.tensor([[nxt]], device=DEV)
            with torch.inference_mode():
                out = model(input_ids=step_in, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(torch.argmax(out.logits[0, -1]).item())
        torch.cuda.synchronize()
    dec = summarize(prof, steps)
    log(label, "profile prefill cuda_us", pre["cuda_us_per_step"],
        "decode cuda_us/step", dec["cuda_us_per_step"],
        "launches/step", dec["launches_per_step"])
    return dict(prefill=pre, decode=dec)

def memory_now():
    return dict(alloc_gib=torch.cuda.memory_allocated(DEV) / 2**30,
                peak_gib=torch.cuda.max_memory_allocated(DEV) / 2**30,
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)

# ---------------- stages ----------------
def stage_direct(optimized):
    label = "direct-opt" if optimized else "direct-base"
    log(label, "start pid", os.getpid())
    preflight()
    t0 = time.time()
    dm = build_direct(optimized)
    # first forward compile
    ids = dm.tok(r20.PROMPTS[0], add_special_tokens=False)["input_ids"]
    t = time.time(); _ = forward_logits(dm.model, ids)
    torch.cuda.synchronize(DEV); first_forward_s = time.time() - t
    uv_bytes = sum(m.uv_U.numel() * 4 + m.uv_V.numel() * 4
                   for m in dm.packed_modules.values()
                   if hasattr(m, "uv_U") and m.uv_U is not None)
    resident = dict(dm.resident)
    resident["uv_effective_fp32_bytes_novel"] = uv_bytes
    resident["total_resident_weight_bytes_novel"] = (
        resident["codes_bytes"] + resident["scales_bytes"]
        + resident["protected_bytes"] + uv_bytes)
    acc, arrays = accuracy(dm.model, dm.tok, lambda c: dm.switch(c), label)
    dm.switch("novel")
    perf = perf_eager(dm.model, dm.tok, label)
    graph = perf_graph(dm.model, dm.tok, label)
    prof = profile_summary(dm.model, dm.tok, label)
    result = dict(label=label, pid=os.getpid(), finished_jst=now_jst(),
                  load_timing=dm.timing, resident=resident,
                  first_forward_s=first_forward_s, accuracy=acc,
                  perf=perf, graph=graph, profile=prof,
                  memory=memory_now(), wall_s=time.time() - t0)
    np.savez_compressed(DEST / f"{label}-arrays{SUFFIX}.npz", **arrays)
    (DEST / f"{label}-results{SUFFIX}.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False, default=str))
    log(label, "DONE wall", result["wall_s"])
    return result

def stage_restored():
    label = "restored"
    log(label, "start pid", os.getpid())
    preflight()
    t0 = time.time()
    cli = load_mod("cli_r202",
                   HERE.parent / "myrmex_working_cli.py")
    wm = cli.WorkingModel(str(r20.PKG))
    wm.switch("novel")
    audit_asis = r20.audit_params(wm.model)
    mem_asis = memory_now()
    vision_bytes = 0
    for module in wm.model.model.visual.modules():
        for k, p in list(module._parameters.items()):
            if p is not None:
                vision_bytes += p.numel() * p.element_size()
                module._parameters[k] = nn.Parameter(
                    torch.empty(0, device="meta"), requires_grad=False)
        for k, b in list(module._buffers.items()):
            if b is not None:
                vision_bytes += b.numel() * b.element_size()
                module._buffers[k] = torch.empty(0, device="meta")
    torch.cuda.empty_cache()
    audit_text = r20.audit_params(wm.model)
    log(label, "vision_freed", vision_bytes,
        "text_param_bytes", audit_text["total_param_bytes"])
    acc, arrays = accuracy(wm.model, wm.tok, lambda c: wm.switch(c), label)
    wm.switch("novel")
    perf = perf_eager(wm.model, wm.tok, label)
    graph = perf_graph(wm.model, wm.tok, label)
    prof = profile_summary(wm.model, wm.tok, label)
    result = dict(label=label, pid=os.getpid(), finished_jst=now_jst(),
                  load_timing=getattr(wm, "timing", {}),
                  vision_freed_bytes=vision_bytes,
                  audit_asis_total_param_bytes=audit_asis["total_param_bytes"],
                  audit_textonly_total_param_bytes=audit_text["total_param_bytes"],
                  memory_asis=mem_asis, accuracy=acc, perf=perf, graph=graph,
                  profile=prof, memory=memory_now(), wall_s=time.time() - t0)
    np.savez_compressed(DEST / f"{label}-arrays{SUFFIX}.npz", **arrays)
    (DEST / f"{label}-results{SUFFIX}.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False, default=str))
    log(label, "DONE wall", result["wall_s"])
    return result

# ---------------- compare / report ----------------
def compare_pair(ref_label, cand_label):
    ra = np.load(DEST / f"{ref_label}-arrays{SUFFIX}.npz")
    ca = np.load(DEST / f"{cand_label}-arrays{SUFFIX}.npz")
    def logit_stats(a, b):
        d = b.astype(np.float64) - a.astype(np.float64)
        return dict(max_abs=float(np.abs(d).max()),
                    rel_rmse=float(np.sqrt((d ** 2).mean())
                                   / np.sqrt((a.astype(np.float64) ** 2).mean())),
                    top1_agree=float((np.argmax(a, axis=-1)
                                      == np.argmax(b, axis=-1)).mean()))
    out = dict(prompt_logits=logit_stats(ra["prompt_logits_novel"],
                                         ca["prompt_logits_novel"]),
               prompt0_none=logit_stats(ra["prompt0_logits_none"],
                                        ca["prompt0_logits_none"]),
               texts={}, generations={})
    for name, _ in r20.TEXTS:
        out["texts"][name] = dict(top1_agreement=float(
            (ra[f"top1_{name}"] == ca[f"top1_{name}"]).mean()))
    for i in range(2):
        rg, cg = ra[f"gen_ids_{i}"], ca[f"gen_ids_{i}"]
        match = rg == cg
        out["generations"][str(i)] = dict(
            identical=bool(match.all()), match_rate=float(match.mean()),
            first_divergence=(int(np.argmax(~match)) if not match.all() else None))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main",
                    choices=["main", "direct-base", "direct-opt", "restored"])
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.stage == "direct-base": stage_direct(False); return 0
    if args.stage == "direct-opt": stage_direct(True); return 0
    if args.stage == "restored": stage_restored(); return 0
    if (DEST / f"compression-r21-results{SUFFIX}.json").exists():
        raise RuntimeError("R21 results already exist; refusing duplicate run")
    state = preflight()
    started = time.time()
    start_info = dict(pid=os.getpid(), started_jst=now_jst(), dest=str(DEST),
                      preflight=state)
    (DEST / f"start{SUFFIX}.json").write_text(json.dumps(start_info, indent=1))
    log("R21 start pid", os.getpid(), "dest", DEST)
    env = dict(os.environ)
    env.update(R21_SUFFIX=SUFFIX, PYTHONDONTWRITEBYTECODE="1",
               TRITON_CACHE_DIR=str(DEST / "cache" / "triton"),
               XDG_CACHE_HOME=str(DEST / "cache"),
               HF_HOME=str(DEST / "cache" / "hf"))

    for stage in ["direct-base", "direct-opt", "restored"]:
        if time.time() - started > DEADLINE_S:
            raise RuntimeError("6h deadline exceeded before " + stage)
        check_limits(f"before-{stage}")
        log("launch stage", stage)
        with open(DEST / f"stage-{stage}{SUFFIX}.log", "w") as lf:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--stage", stage],
                stdout=lf, stderr=subprocess.STDOUT, env=env,
                timeout=DEADLINE_S - (time.time() - started))
        log("stage", stage, "exit", proc.returncode)
        if proc.returncode != 0:
            raise RuntimeError(f"stage {stage} failed rc={proc.returncode}")
        check_limits(f"after-{stage}")
    base = json.loads((DEST / f"direct-base-results{SUFFIX}.json").read_text())
    opt = json.loads((DEST / f"direct-opt-results{SUFFIX}.json").read_text())
    rest = json.loads((DEST / f"restored-results{SUFFIX}.json").read_text())
    comp = dict(opt_vs_restored=compare_pair("restored", "direct-opt"),
                opt_vs_base=compare_pair("direct-base", "direct-opt"),
                base_vs_restored=compare_pair("restored", "direct-base"))
    # graph id checks vs eager greedy (same stage)
    graph_checks = {}
    for label, res in [("direct-base", base), ("direct-opt", opt),
                       ("restored", rest)]:
        eager_ids = res["perf"]["gen_ids"]
        graph_checks[label] = dict(
            item_match=res["graph"]["item"]["gen_ids"] == eager_ids,
            nosync_match=res["graph"]["nosync"]["gen_ids"] == eager_ids)
    free = os.statvfs(DEST)
    results = dict(started_jst=start_info["started_jst"],
                   finished_jst=now_jst(), elapsed_s=time.time() - started,
                   pid=os.getpid(), preflight=state,
                   direct_base=base, direct_opt=opt, restored=rest,
                   comparison=comp, graph_checks=graph_checks,
                   nvme_free_end_bytes=free.f_bavail * free.f_frsize)
    (DEST / f"compression-r21-results{SUFFIX}.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False, default=str))
    log("Results saved to", DEST)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
