"""CLI constitution integrity verifier with real RFC 8032 Ed25519 signature verification."""
from __future__ import annotations
import argparse, hashlib, json, os, sys

_Q = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _Q - 2, _Q)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)


def _ed_add(P, Q):
    x1, y1, z1, t1 = P
    x2, y2, z2, t2 = Q
    a = ((y1 - x1) * (y2 - x2)) % _Q
    b = ((y1 + x1) * (y2 + x2)) % _Q
    c = (t1 * 2 * _D * t2) % _Q
    d = (z1 * 2 * z2) % _Q
    e, f, g, h = (b - a) % _Q, (d - c) % _Q, (d + c) % _Q, (b + a) % _Q
    return ((e * f) % _Q, (g * h) % _Q, (f * g) % _Q, (e * h) % _Q)


def _ed_mul(P, e):
    r = (0, 1, 1, 0)
    while e > 0:
        if e & 1:
            r = _ed_add(r, P)
        P = _ed_add(P, P)
        e >>= 1
    return r


def _ed_decode_pt(b: bytes):
    y = int.from_bytes(b, "little") & ((1 << 255) - 1)
    if y >= _Q:
        raise ValueError("y>=q")
    x2 = ((y * y - 1) * pow((_D * y * y + 1) % _Q, _Q - 2, _Q)) % _Q
    x = pow(x2, (_Q + 3) // 8, _Q)
    if (x * x - x2) % _Q != 0:
        x = (x * _I) % _Q
    if (x * x - x2) % _Q != 0:
        raise ValueError("not on curve")
    if (x & 1) != (b[31] >> 7):
        x = _Q - x
    return (x, y, 1, (x * y) % _Q)


def _ed_encode_pt(P) -> bytes:
    x, y, z, _ = P
    zi = pow(z, _Q - 2, _Q)
    xp, yp = (x * zi) % _Q, (y * zi) % _Q
    out = bytearray(yp.to_bytes(32, "little"))
    if xp & 1:
        out[31] |= 0x80
    return bytes(out)


def verify_ed25519(msg: bytes, sig: bytes, pub: bytes) -> bool:
    if len(sig) != 64 or len(pub) != 32:
        return False
    try:
        A = _ed_decode_pt(pub)
        R = _ed_decode_pt(sig[:32])
        S = int.from_bytes(sig[32:], "little")
        if S >= _L:
            return False
        k = int.from_bytes(hashlib.sha512(sig[:32] + pub + msg).digest(), "little") % _L
        _B = _ed_decode_pt((4 * pow(5, _Q - 2, _Q) % _Q).to_bytes(32, "little"))
        return _ed_encode_pt(_ed_mul(_B, S)) == _ed_encode_pt(_ed_add(R, _ed_mul(A, k)))
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--constitution", required=True)
    ap.add_argument("--evaluator", required=True)
    ap.add_argument("--trust-anchor", required=True)
    args = ap.parse_args()
    for p in (args.constitution, args.evaluator, args.trust_anchor, args.constitution + ".sig", args.evaluator + ".sig"):
        if not os.path.exists(p):
            print(f"TAMPER_OR_MISSING: {p}", file=sys.stderr)
            return 1
    with open(args.trust_anchor, "r", encoding="utf-8") as f:
        pub = bytes.fromhex(str(json.load(f).get("public_key_hex", "")))
    for p in (args.constitution, args.evaluator):
        msg = open(p, "rb").read()
        sig = bytes.fromhex(open(p + ".sig", "r", encoding="utf-8").read().strip())
        if not verify_ed25519(msg, sig, pub):
            print(f"ED25519_VERIFY_FAILED: {p}", file=sys.stderr)
            return 1
    const = json.load(open(args.constitution, "r", encoding="utf-8"))
    if not (0.19 <= float(const.get("novelty_corridor_min", 0)) <= 0.25 and 0.25 <= float(const.get("novelty_corridor_max", 0)) <= 0.31):
        print("CONSTITUTION_BOUNDS_FAILED", file=sys.stderr)
        return 1
    print("verify_constitution: OK (Ed25519 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
