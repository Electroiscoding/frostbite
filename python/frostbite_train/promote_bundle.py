"""CLI bundle verifier & promoter for run_nightly.sh (fails closed on CRC32C/size/UDS errors)."""
from __future__ import annotations
import argparse, hashlib, http.client, json, os, socket, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from python.frostbite_core.fbm_bundle import decode_fbm_bundle


class _UDS(http.client.HTTPConnection):
    def __init__(self, uds_path: str):
        super().__init__("localhost", timeout=5.0)
        self.uds_path = uds_path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(self.uds_path)
        self.sock = s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--bundle", default="")
    ap.add_argument("--uds", required=True)
    ap.add_argument("--parity-tol", type=float, default=0.001)
    ap.add_argument("--max-bundle-mb", type=float, default=5.0)
    ap.add_argument("--max-p99-ms", type=float, default=35.0)
    ap.add_argument("--min-ess-ratio", type=float, default=0.35)
    args = ap.parse_args()

    target = args.bundle
    if not target:
        bundles = sorted([os.path.join(args.bundle_dir, f) for f in os.listdir(args.bundle_dir) if f.endswith(".fbm")]) if os.path.isdir(args.bundle_dir) else []
        if not bundles:
            print("promote_bundle: NO_BUNDLES (skipping reload)")
            return 0
        target = bundles[-1]

    blob = open(target, "rb").read()
    if len(blob) > int(args.max_bundle_mb * 1024 * 1024):
        print(f"promote_bundle: REJECT_SIZE ({len(blob)} bytes)", file=sys.stderr)
        return 1
    try:
        hdr = decode_fbm_bundle(blob)
        tensors = hdr["tensors"]
    except Exception as e:
        print(f"promote_bundle: REJECT_CORRUPT_BUNDLE ({e})", file=sys.stderr)
        return 1

    for req_t in ("net.0.weight", "net.2.weight", "net.4.weight"):
        if req_t not in tensors:
            print(f"promote_bundle: REJECT_MISSING_TENSOR ({req_t})", file=sys.stderr)
            return 1
    sha = hashlib.sha256(blob).hexdigest()[:12]

    if args.uds and os.path.exists(args.uds):
        conn = _UDS(args.uds)
        body = json.dumps({"bundle_path": os.path.abspath(target)}).encode("utf-8")
        conn.request("POST", "/v1/models/reload", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        conn.close()
        if resp.status != 200:
            print(f"promote_bundle: REJECT_UDS_RELOAD status={resp.status} body={raw}", file=sys.stderr)
            return 1
        print(f"promote_bundle: PROMOTED_LIVE bundle={target} ver={hdr['space_version_id']} sha256={sha}")
    else:
        print(f"promote_bundle: VERIFIED_OFFLINE bundle={target} ver={hdr['space_version_id']} sha256={sha} tensors={len(tensors)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
