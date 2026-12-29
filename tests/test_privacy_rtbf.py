"""F039: DELETE /v1/users/{id} Right-to-be-Forgotten purge across RAM, ring buffer, and SQLite."""
import http.client
import json
import os
import socket
import sqlite3
import subprocess
import time


class UDSHTTPConnection(http.client.HTTPConnection):
    def __init__(self, uds_path: str):
        super().__init__("localhost")
        self.uds_path = uds_path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self.uds_path)


def test_privacy_rtbf(tmp_path):
    sock_path = str(tmp_path / "frostbite_rtbf.sock")
    db_path = str(tmp_path / "rtbf.db")
    proc = subprocess.Popen(
        ["./build/frostbite-serve", "--uds", sock_path, "--db", db_path, "--tcp-port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(50):
            if os.path.exists(sock_path):
                break
            time.sleep(0.05)
        assert os.path.exists(sock_path)

        def req(method: str, path: str, body=None):
            conn = UDSHTTPConnection(sock_path)
            payload = json.dumps(body) if body is not None else ""
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8")
            conn.close()
            return resp.status, json.loads(data)

        code, _ = req("POST", "/v1/items/upsert", {"post_id": "p1", "author_id": "a1", "text": "hello privacy world"})
        assert code == 200
        code, _ = req(
            "POST",
            "/v1/events/batch",
            {
                "batch_id": "b1",
                "events": [
                    {
                        "event_id": "ev-rtbf-1",
                        "user_id": "victim-user",
                        "post_id": "p1",
                        "author_id": "a1",
                        "event_type": "save",
                        "client_ts_ms": 1700000000000,
                        "server_ts_ms": 1700000000100,
                    }
                ],
            },
        )
        assert code == 202

        code, res = req("DELETE", "/v1/users/victim-user")
        assert code == 200 and res["status"] == "purged"

        con = sqlite3.connect(db_path)
        cnt = con.execute("SELECT COUNT(*) FROM events WHERE user_id = ?", ("victim-user",)).fetchone()[0]
        con.close()
        assert cnt == 0
    finally:
        proc.terminate()
        proc.wait(timeout=5)
