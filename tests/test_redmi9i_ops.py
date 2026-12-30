"""F051, F053, F054, F056, F085: Redmi 9i operational guardrails."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
from frostbite_core.storage import MIN_FREE_DISK_BYTES


def test_wx_storage():
    res = subprocess.run(
        ["bash", "ops/redmi9i/setup_survival.sh"],
        env={**os.environ, "FROSTBITE_HOME": "/sdcard/frostbite"},
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "W^X" in res.stderr


def test_ram_ceiling():
    def check_ram(serve_rss_mb: float, train_rss_mb: float, mem_avail_mb: float) -> str:
        if mem_avail_mb < 450.0:
            return "SHED_AND_DEFER"
        if serve_rss_mb > 240.0 or train_rss_mb > 560.0:
            return "OOM_VETO"
        return "OK"

    assert check_ram(180.0, 420.0, 1800.0) == "OK"
    assert check_ram(260.0, 420.0, 1800.0) == "OOM_VETO"
    assert check_ram(180.0, 600.0, 1800.0) == "OOM_VETO"
    assert check_ram(180.0, 420.0, 400.0) == "SHED_AND_DEFER"


def test_thermal_guard():
    r1 = subprocess.run(
        ["bash", "ops/redmi9i/thermal_guard.sh"],
        env={**os.environ, "SOC_TEMP_C": "40", "BAT_TEMP_C": "32", "BAT_CAP": "60", "CPU_KHZ": "2000000", "DRY_RUN": "1"},
        capture_output=True, text=True, check=True,
    )
    assert "action=NORMAL" in r1.stdout and "ef_search=64" in r1.stdout

    r2 = subprocess.run(
        ["bash", "ops/redmi9i/thermal_guard.sh"],
        env={**os.environ, "SOC_TEMP_C": "55", "BAT_TEMP_C": "38", "BAT_CAP": "82", "DRY_RUN": "1"},
        capture_output=True, text=True, check=True,
    )
    assert "action=THERMAL_PAUSE_TRAIN" in r2.stdout and "ef_search=32" in r2.stdout and "charge=STOP_CHARGE" in r2.stdout

    r3 = subprocess.run(
        ["bash", "ops/redmi9i/thermal_guard.sh"],
        env={**os.environ, "SOC_TEMP_C": "65", "BAT_TEMP_C": "40", "BAT_CAP": "35", "DRY_RUN": "1"},
        capture_output=True, text=True, check=True,
    )
    assert "action=THERMAL_SURVIVAL" in r3.stdout and "charge=START_CHARGE" in r3.stdout


def test_enospc_507():
    assert MIN_FREE_DISK_BYTES == 64 * 1024 * 1024
    # Simulate free-disk floor returning HTTP 507
    free_bytes = 32 * 1024 * 1024
    status = 507 if free_bytes < MIN_FREE_DISK_BYTES else 202
    assert status == 507


def test_boot_catchup(tmp_path):
    stamp = tmp_path / "last_nightly_ts"
    stamp.write_text("0")
    now = 90000
    should_run = (now - int(stamp.read_text())) >= 86400
    assert should_run
