"""F027, F072, F084: cool-bohr Hexagonal UDS Adapter resilience, outbox & SIGKILL e2e fallback."""
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time

COOL_BOHR_PWS = "/home/soham/Documents/antigravity/cool-bohr/phone-whisper-server"
sys.path.insert(0, COOL_BOHR_PWS)

from adapters.frostbite.client import FrostbiteClient


def _uds_req(sock_path: str, method: str, path: str, body=None):
    class U(http.client.HTTPConnection):
        def connect(self):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(sock_path)
            self.sock = s

    c = U("localhost", timeout=2.0)
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    c.request(method, path, body=raw, headers={"Content-Type": "application/json", "Content-Length": str(len(raw))})
    r = c.getresponse()
    d = json.loads(r.read().decode("utf-8"))
    c.close()
    return r.status, d


def test_circuit_breaker_and_fallback():
    client = FrostbiteClient(uds_path="/tmp/nonexistent_frostbite.sock", tcp_port=19999, hard_timeout_s=0.02, cooldown_s=0.1)
    assert client.state == "CLOSED"
    for _ in range(5):
        assert client.rank({"request_id": "r", "user_id": "u", "limit": 5}) is None
    assert client.state == "OPEN"
    time.sleep(0.12)
    assert client._allow_request() is True
    assert client.state == "HALF_OPEN"
    # Simulate 3 consecutive successes -> CLOSED
    for _ in range(3):
        client._record_result(True)
    assert client.state == "CLOSED"


def test_outbox_reconciliation(tmp_path):
    sock_path = str(tmp_path / "fb_outbox.sock")
    client = FrostbiteClient(uds_path=sock_path, tcp_port=19998, hard_timeout_s=0.2)
    for i in range(5):
        client.enqueue_outbox(
            "/v1/events/batch",
            {"batch_id": f"b-{i}", "events": [{"event_id": f"e-{i}", "user_id": "u1", "post_id": "p1", "author_id": "a1", "event_type": "save"}]},
        )
    # Offline -> nothing flushed, queue retained
    assert client.flush_outbox() == 0
    assert len(client.outbox) == 5

    # Bring frostbite-serve online -> outbox reconciles completely
    proc = subprocess.Popen(["./build/frostbite-serve", "--uds", sock_path, "--tcp-port", "0"])
    try:
        for _ in range(50):
            if os.path.exists(sock_path):
                break
            time.sleep(0.05)
        assert client.flush_outbox() == 5
        assert len(client.outbox) == 0
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_sigkill_e2e(tmp_path):
    sock_path = str(tmp_path / "fb_e2e.sock")
    proc = subprocess.Popen(["./build/frostbite-serve", "--uds", sock_path, "--tcp-port", "0"])
    try:
        for _ in range(50):
            if os.path.exists(sock_path):
                break
            time.sleep(0.05)
        code, _ = _uds_req(sock_path, "POST", "/v1/items/upsert", {"post_id": "p-live", "author_id": "a1", "text": "hello live bridge"})
        assert code == 200
        client = FrostbiteClient(uds_path=sock_path, tcp_port=19997, hard_timeout_s=0.2)
        res = client.rank({"request_id": "e2e-1", "user_id": "u1", "limit": 5})
        assert res is not None and res["items"][0]["post_id"] == "p-live"

        # Kill frostbite-serve mid-flight -> adapter returns None cleanly (lossless fallback)
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=5)
        assert client.rank({"request_id": "e2e-2", "user_id": "u1", "limit": 5}) is None
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
