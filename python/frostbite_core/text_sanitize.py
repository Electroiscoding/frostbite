"""Keyed SipHash-2-4, Unicode NFKC/homoglyph/RAG-PULL sanitizer, and 64-bit Charikar SimHash."""
from __future__ import annotations

import os
import re
import secrets
import struct
import unicodedata
from collections import defaultdict
from typing import Dict, List, Set, Tuple

_CONFUSABLE_MAP = str.maketrans({
    "\u0430": "a", "\u0410": "a",  # Cyrillic a
    "\u0435": "e", "\u0415": "e",  # Cyrillic e
    "\u043e": "o", "\u041e": "o",  # Cyrillic o
    "\u0440": "p", "\u0420": "p",  # Cyrillic r -> p
    "\u0441": "c", "\u0421": "c",  # Cyrillic s -> c
    "\u0443": "y", "\u0423": "y",  # Cyrillic u -> y
    "\u0445": "x", "\u0425": "x",  # Cyrillic h -> x
    "\u0456": "i", "\u0406": "i",  # Cyrillic i
    "\u0458": "j", "\u0408": "j",  # Cyrillic j
    "\u04bb": "h", "\u04ba": "h",
    "\u03b1": "a", "\u03bf": "o", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03c1": "p",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
})

_STRIP_CATS = frozenset({"Cf", "Cc", "Mn"})


def load_or_create_siphash_key(key_path: str) -> bytes:
    if os.path.exists(key_path):
        with open(key_path, "rb") as f:
            k = f.read()
        if len(k) == 16:
            return k
    os.makedirs(os.path.dirname(os.path.abspath(key_path)) or ".", exist_ok=True)
    k = secrets.token_bytes(16)
    with open(key_path, "wb") as f:
        f.write(k)
    os.chmod(key_path, 0o600)
    return k


def _rotl64(x: int, b: int) -> int:
    return ((x << b) | (x >> (64 - b))) & 0xFFFFFFFFFFFFFFFF


def _sipround(v0: int, v1: int, v2: int, v3: int) -> Tuple[int, int, int, int]:
    v0 = (v0 + v1) & 0xFFFFFFFFFFFFFFFF
    v1 = _rotl64(v1, 13) ^ v0
    v0 = _rotl64(v0, 32)
    v2 = (v2 + v3) & 0xFFFFFFFFFFFFFFFF
    v3 = _rotl64(v3, 16) ^ v2
    v0 = (v0 + v3) & 0xFFFFFFFFFFFFFFFF
    v3 = _rotl64(v3, 21) ^ v0
    v2 = (v2 + v1) & 0xFFFFFFFFFFFFFFFF
    v1 = _rotl64(v1, 17) ^ v2
    v2 = _rotl64(v2, 32)
    return v0, v1, v2, v3


def siphash24(key16: bytes, data: bytes) -> int:
    if len(key16) != 16:
        raise ValueError("SipHash-2-4 requires a 16-byte key")
    k0, k1 = struct.unpack("<QQ", key16)
    v0 = 0x736F6D6570736575 ^ k0
    v1 = 0x646F72616E646F6D ^ k1
    v2 = 0x6C7967656E657261 ^ k0
    v3 = 0x7465646279746573 ^ k1
    M = 0xFFFFFFFFFFFFFFFF

    n = len(data)
    blocks = n // 8
    for i in range(blocks):
        (m,) = struct.unpack_from("<Q", data, i * 8)
        v3 ^= m
        for _ in range(2):
            v0 = (v0 + v1) & M; v1 = (((v1 << 13) | (v1 >> 51)) & M) ^ v0; v0 = ((v0 << 32) | (v0 >> 32)) & M
            v2 = (v2 + v3) & M; v3 = (((v3 << 16) | (v3 >> 48)) & M) ^ v2
            v0 = (v0 + v3) & M; v3 = (((v3 << 21) | (v3 >> 43)) & M) ^ v0
            v2 = (v2 + v1) & M; v1 = (((v1 << 17) | (v1 >> 47)) & M) ^ v2; v2 = ((v2 << 32) | (v2 >> 32)) & M
        v0 ^= m

    tail = data[blocks * 8 :]
    b = (n & 0xFF) << 56
    for idx, byte in enumerate(tail):
        b |= byte << (8 * idx)

    v3 ^= b
    for _ in range(2):
        v0 = (v0 + v1) & M; v1 = (((v1 << 13) | (v1 >> 51)) & M) ^ v0; v0 = ((v0 << 32) | (v0 >> 32)) & M
        v2 = (v2 + v3) & M; v3 = (((v3 << 16) | (v3 >> 48)) & M) ^ v2
        v0 = (v0 + v3) & M; v3 = (((v3 << 21) | (v3 >> 43)) & M) ^ v0
        v2 = (v2 + v1) & M; v1 = (((v1 << 17) | (v1 >> 47)) & M) ^ v2; v2 = ((v2 << 32) | (v2 >> 32)) & M
    v0 ^= b
    v2 ^= 0xFF
    for _ in range(4):
        v0 = (v0 + v1) & M; v1 = (((v1 << 13) | (v1 >> 51)) & M) ^ v0; v0 = ((v0 << 32) | (v0 >> 32)) & M
        v2 = (v2 + v3) & M; v3 = (((v3 << 16) | (v3 >> 48)) & M) ^ v2
        v0 = (v0 + v3) & M; v3 = (((v3 << 21) | (v3 >> 43)) & M) ^ v0
        v2 = (v2 + v1) & M; v1 = (((v1 << 17) | (v1 >> 47)) & M) ^ v2; v2 = ((v2 << 32) | (v2 >> 32)) & M
    return (v0 ^ v1 ^ v2 ^ v3) & M


def sanitize_text(raw: str, max_bytes: int = 4096) -> Tuple[str, float]:
    s = str(raw or "")
    total_chars = max(len(s), 1)
    stripped = 0
    cleaned_chars: List[str] = []
    for ch in s:
        if ch in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat in _STRIP_CATS or (0xE0000 <= ord(ch) <= 0xE007F):
            stripped += 1
            continue
        cleaned_chars.append(ch)
    norm = unicodedata.normalize("NFKC", "".join(cleaned_chars))
    norm = norm.translate(_CONFUSABLE_MAP).lower()
    norm = re.sub(r"\s+", " ", norm).strip()
    b = norm.encode("utf-8")
    if len(b) > max_bytes:
        norm = b[:max_bytes].decode("utf-8", errors="ignore").strip()
    anomaly_ratio = stripped / total_chars
    return norm, anomaly_ratio


def charikar_simhash64(text: str, key16: bytes) -> int:
    clean, _ = sanitize_text(text)
    if not clean:
        return 0
    tokens = clean.split()
    shingles = tokens + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    if not shingles:
        shingles = [clean]
    acc = [0] * 64
    for tok in shingles:
        h = siphash24(key16, tok.encode("utf-8"))
        for bit in range(64):
            acc[bit] += 1 if ((h >> bit) & 1) else -1
    out = 0
    for bit in range(64):
        if acc[bit] >= 0:
            out |= 1 << bit
    return out


class SimHashIndex:
    """4x16-bit permuted table index catching Hamming distance <= 3 in O(1) candidate lookup."""

    def __init__(self, max_hamming: int = 3) -> None:
        self.max_hamming = max_hamming
        self.tables: List[Dict[int, List[Tuple[str, int]]]] = [defaultdict(list) for _ in range(4)]

    @staticmethod
    def _bands(sig: int) -> Tuple[int, int, int, int]:
        return (
            sig & 0xFFFF,
            (sig >> 16) & 0xFFFF,
            (sig >> 32) & 0xFFFF,
            (sig >> 48) & 0xFFFF,
        )

    def add(self, post_id: str, sig: int) -> None:
        for t_idx, band in enumerate(self._bands(sig)):
            self.tables[t_idx][band].append((post_id, sig))

    def query_near_duplicates(self, sig: int) -> Set[str]:
        hits: Set[str] = set()
        for t_idx, band in enumerate(self._bands(sig)):
            for pid, cand_sig in self.tables[t_idx].get(band, ()):
                if (sig ^ cand_sig).bit_count() <= self.max_hamming:
                    hits.add(pid)
        return hits
