import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.text_sanitize import (
    SimHashIndex,
    charikar_simhash64,
    load_or_create_siphash_key,
    sanitize_text,
    siphash24,
)


def test_siphash_rfc_vector_and_key(tmp_path):
    # Official SipHash-2-4 test vector: key 00..0f, msg 00..0e -> a129ca6149be45e5
    key = bytes(range(16))
    msg = bytes(range(15))
    assert siphash24(key, msg) == 0xA129CA6149BE45E5

    kpath = str(tmp_path / "sip.key")
    k1 = load_or_create_siphash_key(kpath)
    k2 = load_or_create_siphash_key(kpath)
    assert len(k1) == 16 and k1 == k2


def test_unicode_rag_pull_and_simhash():
    key = bytes(range(16))
    base = "sovereign edge ai on redmi 9i"
    base_sig = charikar_simhash64(base, key)

    for i in range(100):
        # Zero-width joiners, RTL bidi overrides, Cyrillic homoglyphs, tag chars
        obf = (
            "\u202e\u200b\u200d"
            + "s\u043evere\u0456gn \u0435dg\u0435 \u0430i \u043en r\u0435dmi 9i"
            + ("\u200c" * (i % 5))
            + "\U000e0020"
        )
        norm, ratio = sanitize_text(obf)
        assert norm == base
        assert ratio > 0.0
        sig = charikar_simhash64(obf, key)
        assert (base_sig ^ sig).bit_count() <= 1


def test_simhash_4x16_dedup():
    key = bytes(range(16))
    idx = SimHashIndex(max_hamming=3)
    s1 = charikar_simhash64("mint claw token drop live now", key)
    idx.add("p1", s1)
    # Flip 2 bits -> must still be caught in O(1)
    s2 = s1 ^ 0b101
    assert "p1" in idx.query_near_duplicates(s2)
    # Flip 10 bits -> not a near-duplicate
    s3 = s1 ^ 0x3FF
    assert "p1" not in idx.query_near_duplicates(s3)


def test_hashdos_uniformity_and_speed():
    key = os.urandom(16)
    buckets = [0] * 1024
    t0 = time.perf_counter()
    for i in range(10_000):
        h = siphash24(key, f"adversarial_collision_probe_{i}".encode("utf-8"))
        buckets[h % 1024] += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert max(buckets) < 35, f"Bucket skew detected: max={max(buckets)}"
    assert dt_ms < 1000.0, f"10K hashes too slow: {dt_ms:.1f} ms"
