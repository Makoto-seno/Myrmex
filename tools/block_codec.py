"""CPU reference encoder for one Myrmex matrix payload (not the training pipeline)."""
import numpy as np


def encode(weights, bits):
    """Round to signed INT3/4 with one little-endian FP16 scale per 128 values."""
    w = np.asarray(weights, dtype=np.float32)
    if bits not in (3, 4) or w.ndim != 2 or not w.size or w.shape[1] % 128:
        raise ValueError("Expected a nonempty matrix with width divisible by 128 and 3 or 4 bits")
    if not np.isfinite(w).all():
        raise ValueError("Weights must be finite")
    groups = w.reshape(-1, 128)
    limit = 1 << (bits - 1)
    scales = np.maximum(groups.max(1) / (limit - 1), -groups.min(1) / limit)
    if np.any(scales > 65504):
        raise ValueError("Scale exceeds FP16 range")
    scales = np.maximum(scales, 2.0**-24).astype("<f2")
    codes = np.clip(np.rint(groups / scales[:, None]), -limit, limit - 1).astype(np.int16)
    raw = (codes.ravel() & (2 * limit - 1)).astype(np.uint8)
    payload = np.packbits((raw[:, None] >> np.arange(bits)) & 1, bitorder="little")
    return payload.tobytes() + scales.tobytes()


def decode(payload, shape, bits):
    m, n = shape
    if bits not in (3, 4) or m <= 0 or n <= 0 or n % 128:
        raise ValueError("Invalid shape or precision")
    size = m * n * bits // 8
    if len(payload) != size + m * n // 64:
        raise ValueError("Unexpected payload size")
    packed = np.frombuffer(payload, dtype=np.uint8, count=size)
    u = np.unpackbits(packed, bitorder="little").reshape(-1, bits) @ (1 << np.arange(bits))
    signed = np.where(u >= 1 << (bits - 1), u - (1 << bits), u)
    scales = np.frombuffer(payload, dtype="<f2", offset=size).astype(np.float32)
    return (signed.astype(np.float32).reshape(-1, 128) * scales[:, None]).reshape(m, n)


if __name__ == "__main__":
    for b in (3, 4):
        k = 1 << (b - 1)
        x = np.resize(np.arange(-k, k), (3, 256)).astype(np.float32)
        x[0] = 0
        x[1] *= 0.125
        np.testing.assert_array_equal(decode(encode(x, b), x.shape, b), x)
    print("INT3 and INT4 round trips passed")
