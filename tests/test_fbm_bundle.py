import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))

from frostbite_core.fbm_bundle import HEADER_SIZE, decode_fbm_bundle, encode_fbm_bundle
from keygen_trust_anchor import generate_trust_anchor


def test_header_crc_and_alignment(tmp_path):
    w = np.arange(-32, 32, dtype=np.int8).reshape(1, 64)
    sc = np.array([0.03125], dtype=np.float32)
    blob = encode_fbm_bundle({"query_w": (w, sc)}, model_kind=3, space_version_id=7)
    assert len(blob) >= HEADER_SIZE
    assert blob[:8] == b"FBMV0001"

    decoded = decode_fbm_bundle(blob, expected_space_version_id=7)
    assert np.array_equal(decoded["tensors"]["query_w"][0], w)
    assert np.allclose(decoded["tensors"]["query_w"][1], sc)

    # Flip 1 byte in payload -> CRC32C must fail closed
    tampered = bytearray(blob)
    tampered[-5] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32C"):
        decode_fbm_bundle(bytes(tampered))

    # Reject > 5.0 MiB bundle
    huge = np.zeros((5_300_000,), dtype=np.int8)
    with pytest.raises(ValueError, match="5.0 MiB"):
        encode_fbm_bundle({"huge": (huge, None)}, model_kind=3, space_version_id=1)


def test_ed25519_trust_anchor_sign_and_tamper(tmp_path):
    anchor_path = str(tmp_path / "trust_anchor.json")
    priv_path = str(tmp_path / "signing_key.pem")
    pub_hex = generate_trust_anchor(anchor_path, priv_path)
    assert len(pub_hex) == 64

    with open(priv_path, "rb") as f:
        priv_pem = f.read()
    with open(anchor_path, "r", encoding="utf-8") as f:
        anchor = json.load(f)
    assert anchor["public_key_hex"] == pub_hex

    w = np.ones((8, 64), dtype=np.int8)
    blob = encode_fbm_bundle({"mlp": (w, np.array([0.01], dtype=np.float32))}, 4, 2, private_key_pem=priv_pem)
    dec = decode_fbm_bundle(blob, public_key_hex=pub_hex, expected_space_version_id=2)
    assert dec["space_version_id"] == 2

    # Tamper signature byte -> verify must raise
    bad_sig = bytearray(blob)
    bad_sig[60] ^= 0x01
    with pytest.raises(Exception):
        decode_fbm_bundle(bytes(bad_sig), public_key_hex=pub_hex)
