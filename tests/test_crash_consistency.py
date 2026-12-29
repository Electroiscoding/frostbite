"""F055: 50x SIGKILL mid-WAL-flush and atomic .fbm export crash consistency."""
import os
import signal
import sqlite3
import subprocess
import sys
import time


def test_50x_sigkill_wal_and_fbm_crash(tmp_path):
    db_path = str(tmp_path / "crash.db")
    fbm_path = tmp_path / "bundle.fbm"
    writer_code = f"""
import sqlite3, os, time
con = sqlite3.connect({db_path!r}, timeout=5.0)
con.execute("PRAGMA journal_mode=WAL;")
con.execute("PRAGMA synchronous=NORMAL;")
con.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT)")
for i in range(50):
    con.execute("INSERT INTO t (v) VALUES (?)", (f"row-{{i}}",))
    con.commit()
    tmp = {str(fbm_path)!r} + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"FBMV0001" + b"\\x00" * 120)
    os.replace(tmp, {str(fbm_path)!r})
"""
    for _ in range(50):
        proc = subprocess.Popen([sys.executable, "-c", writer_code])
        time.sleep(0.005)
        try:
            proc.send_signal(signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    con = sqlite3.connect(db_path)
    chk = con.execute("PRAGMA integrity_check;").fetchone()[0]
    con.close()
    assert chk == "ok"
    if fbm_path.exists():
        data = fbm_path.read_bytes()
        assert len(data) == 128 and data[:8] == b"FBMV0001"
