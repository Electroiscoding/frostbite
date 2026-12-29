"""FBMV0001 128-byte binary bundle encoder/decoder with CRC32C, 64B tensor alignment, and Ed25519."""
from __future__ import annotations

import struct
import time
from typing import Dict, List, Tuple

import numpy as np
try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
except ImportError:  # Termux stdlib+numpy fallback when unsigned/CRC32C-only
    serialization = None
    Ed25519PrivateKey = None
    Ed25519PublicKey = None

MAGIC = b"FBMV0001"
FORMAT_VERSION = 1
HEADER_SIZE = 128
MAX_BUNDLE_BYTES = 5_242_880  # 5.0 MiB constitutional ceiling

# Dtype codes
DTYPE_INT8 = 1
DTYPE_FLOAT32 = 2
DTYPE_UINT8 = 3

# Flags
FLAG_INT8_SYM = 1 << 0
FLAG_TERNARY_158 = 1 << 1
FLAG_ALIGNED_64B = 1 << 2

_DTYPE_FROM_NP = {
    np.dtype("int8"): DTYPE_INT8,
    np.dtype("float32"): DTYPE_FLOAT32,
    np.dtype("uint8"): DTYPE_UINT8,
}
_NP_FROM_DTYPE = {
    DTYPE_INT8: np.dtype("int8"),
    DTYPE_FLOAT32: np.dtype("float32"),
    DTYPE_UINT8: np.dtype("uint8"),
}

# Precomputed Castagnoli CRC32C lookup table
_CRC32C_POLY = 0x82F63B78
_CRC32C_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ _CRC32C_POLY if (_c & 1) else (_c >> 1)
    _CRC32C_TABLE.append(_c)


def crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    for b in data:
        c = _CRC32C_TABLE[(c ^ b) & 0xFF] ^ (c >> 8)
    return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _pad64(buf: bytearray) -> None:
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def encode_fbm_bundle(
    tensors: Dict[str, Tuple[np.ndarray, np.ndarray | None]],
    model_kind: int,
    space_version_id: int,
    private_key_pem: bytes | None = None,
    flags: int = FLAG_INT8_SYM | FLAG_ALIGNED_64B,
    created_unix_ms: int | None = None,
) -> bytes:
    payload = bytearray()
    for name, (arr, scales) in tensors.items():
        name_b = name.encode("utf-8")
        arr_c = np.ascontiguousarray(arr)
        dtype_code = _DTYPE_FROM_NP.get(arr_c.dtype)
        if dtype_code is None:
            raise ValueError(f"Unsupported tensor dtype for {name}: {arr_c.dtype}")

        sc_arr = (
            np.ascontiguousarray(scales, dtype=np.float32).ravel()
            if scales is not None
            else np.empty((0,), dtype=np.float32)
        )
        payload.extend(struct.pack("<H", len(name_b)))
        payload.extend(name_b)
        payload.extend(struct.pack("<BB", dtype_code, arr_c.ndim))
        for d in arr_c.shape:
            payload.extend(struct.pack("<I", int(d)))
        payload.extend(struct.pack("<I", int(sc_arr.size)))
        if sc_arr.size > 0:
            payload.extend(sc_arr.tobytes())
        _pad64(payload)
        payload.extend(arr_c.tobytes())
        _pad64(payload)

    if HEADER_SIZE + len(payload) > MAX_BUNDLE_BYTES:
        raise ValueError(f"Bundle exceeds 5.0 MiB constitutional cap ({HEADER_SIZE + len(payload)} bytes)")

    ts_ms = int(created_unix_ms if created_unix_ms is not None else time.time() * 1000)
    payload_bytes = bytes(payload)
    payload_crc = crc32c(payload_bytes)

    # First 56 bytes: magic(8), format_version(4), model_kind(4), space_version_id(8),
    # created_unix_ms(8), tensor_count(4), flags(4), payload_len_bytes(8), header_crc32c(4), payload_crc32c(4)
    prefix_no_hcrc = struct.pack(
        "<8sIIQQIIQ",
        MAGIC,
        FORMAT_VERSION,
        int(model_kind),
        int(space_version_id),
        ts_ms,
        len(tensors),
        int(flags),
        len(payload_bytes),
    )
    header_crc = crc32c(prefix_no_hcrc)
    first56 = prefix_no_hcrc + struct.pack("<II", header_crc, payload_crc)
    reserved8 = struct.pack("<Q", 0)

    if private_key_pem is not None:
        priv = serialization.load_pem_private_key(private_key_pem, password=None)
        if not isinstance(priv, Ed25519PrivateKey):
            raise TypeError("Expected Ed25519 private key")
        sig = priv.sign(first56 + reserved8 + payload_bytes)
    else:
        sig = b"\x00" * 64

    return first56 + sig + reserved8 + payload_bytes


def decode_fbm_bundle(
    blob: bytes,
    public_key_hex: str | None = None,
    expected_space_version_id: int | None = None,
) -> dict:
    if len(blob) < HEADER_SIZE:
        raise ValueError("Truncated FBM bundle (<128 bytes)")
    if len(blob) > MAX_BUNDLE_BYTES:
        raise ValueError("Bundle exceeds 5.0 MiB constitutional ceiling")

    magic, fmt_ver, model_kind, space_ver, created_ms, tensor_cnt, flags, payload_len, h_crc, p_crc = struct.unpack(
        "<8sIIQQIIQII", blob[:56]
    )
    if magic != MAGIC or fmt_ver != FORMAT_VERSION:
        raise ValueError("Invalid FBM magic or format_version")
    if crc32c(blob[:48]) != h_crc:
        raise ValueError("Header CRC32C mismatch")
    if len(blob) != HEADER_SIZE + payload_len:
        raise ValueError("Payload length mismatch")
    payload = blob[HEADER_SIZE:]
    if crc32c(payload) != p_crc:
        raise ValueError("Payload CRC32C mismatch")
    if expected_space_version_id is not None and space_ver != expected_space_version_id:
        raise ValueError(f"space_version_id mismatch: {space_ver} != {expected_space_version_id}")

    sig = blob[56:120]
    reserved = blob[120:128]
    if public_key_hex is not None:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        pub.verify(sig, blob[:56] + reserved + payload)

    tensors: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    off = 0
    for _ in range(tensor_cnt):
        (name_len,) = struct.unpack_from("<H", payload, off)
        off += 2
        name = payload[off : off + name_len].decode("utf-8")
        off += name_len
        dtype_code, ndim = struct.unpack_from("<BB", payload, off)
        off += 2
        dims = struct.unpack_from(f"<{ndim}I", payload, off)
        off += 4 * ndim
        (sc_cnt,) = struct.unpack_from("<I", payload, off)
        off += 4
        scales = np.frombuffer(payload, dtype=np.float32, count=sc_cnt, offset=off).copy()
        off += 4 * sc_cnt
        if off % 64:
            off += 64 - (off % 64)
        np_dtype = _NP_FROM_DTYPE[dtype_code]
        elem_cnt = int(np.prod(dims)) if dims else 1
        byte_cnt = elem_cnt * np_dtype.itemsize
        arr = np.frombuffer(payload, dtype=np_dtype, count=elem_cnt, offset=off).reshape(dims).copy()
        off += byte_cnt
        if off % 64:
            off += 64 - (off % 64)
        tensors[name] = (arr, scales)

    return {
        "model_kind": model_kind,
        "space_version_id": space_ver,
        "created_unix_ms": created_ms,
        "flags": flags,
        "tensors": tensors,
    }
