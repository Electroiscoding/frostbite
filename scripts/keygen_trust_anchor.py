#!/usr/bin/env python3
"""Generate offline Ed25519 trust anchor keypair for Frostbite Constitution & .fbm bundles."""
from __future__ import annotations

import argparse
import json
import os
import time
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def generate_trust_anchor(trust_anchor_path: str, private_key_path: str) -> str:
    priv = Ed25519PrivateKey.generate()
    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    os.makedirs(os.path.dirname(os.path.abspath(trust_anchor_path)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(private_key_path)) or ".", exist_ok=True)

    if os.path.exists(trust_anchor_path):
        os.chmod(trust_anchor_path, 0o644)
    if os.path.exists(private_key_path):
        os.chmod(private_key_path, 0o600)

    pub_hex = pub_bytes.hex()
    with open(trust_anchor_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": "Ed25519",
                "public_key_hex": pub_hex,
                "created_unix_ms": int(time.time() * 1000),
            },
            f,
            indent=2,
        )
        f.write("\n")

    with open(private_key_path, "wb") as f:
        f.write(priv_pem)

    os.chmod(trust_anchor_path, 0o444)
    os.chmod(private_key_path, 0o400)
    return pub_hex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trust-anchor", default="constitution/trust_anchor.json")
    ap.add_argument("--private-key", default=".secrets/signing_key.pem")
    args = ap.parse_args()
    pub_hex = generate_trust_anchor(args.trust_anchor, args.private_key)
    print(f"Generated Ed25519 trust anchor: {pub_hex}")


if __name__ == "__main__":
    main()
