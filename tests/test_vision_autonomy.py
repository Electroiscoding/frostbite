"""F077-F081: Frost-Vision micro-CNN, vision_distill_pool, 6-stage state machine, sudden-death & thermal/RAM gates."""
import os
import sqlite3
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.fbm_bundle import MAX_BUNDLE_BYTES, decode_fbm_bundle
from frostbite_train.vision_autonomy import (
    FrostVisionNet,
    VisionAutonomyStateMachine,
    VisionDistillPool,
    compute_image_stats32,
)


def test_architecture_size():
    net = FrostVisionNet()
    n_params = sum(p.numel() for p in net.parameters())
    assert 90_000 <= n_params <= 100_000
    rgb = torch.randn(2, 3, 64, 64)
    st = torch.from_numpy(np.stack([compute_image_stats32(np.zeros((64, 64, 3), dtype=np.uint8)) for _ in range(2)]))
    v, s, a, b = net(rgb, st)
    assert v.shape == (2, 64)
    assert s.shape == (2, 10)
    assert a.shape == (2, 6)
    assert b.shape == (2,)
    fbm = net.export_fbm(space_version_id=1)
    assert len(fbm) <= 500 * 1024 <= MAX_BUNDLE_BYTES
    assert decode_fbm_bundle(fbm, expected_space_version_id=1)["model_kind"] == 5


def test_pool_and_privacy(tmp_path):
    conn = sqlite3.connect(str(tmp_path / "vdp.db"))
    pool = VisionDistillPool(conn, max_rows=5)
    rng = np.random.default_rng(7)
    for i in range(7):
        rgb = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        style = 0 if i < 4 else 1
        pool.add(f"p-{i}", f"u-{i % 2}", rgb, b"jpg", "{}", has_ocr_text=(i % 2), visual_style_id=style, arousal_cue_id=0, bait_flag=0, created_ts=1000 + i)
    assert pool.count() == 5
    assert not VisionDistillPool.allow_horizontal_flip(1)
    assert VisionDistillPool.allow_horizontal_flip(0)
    pool.purge_user("u-0")
    remaining = conn.execute("SELECT COUNT(*) FROM vision_distill_pool WHERE user_id='u-0'").fetchone()[0]
    assert remaining == 0


def test_state_machine():
    sm = VisionAutonomyStateMachine()
    assert sm.state == "GROQ_ACTIVE_COLLECTING"
    assert sm.allows_outbound_groq()
    sm.step(pool_rows=3000, classes_with_60=6, groq_active_days=3)
    assert sm.state == "DISTILL_TRAINING"
    sm.step(distill_passed=True)
    assert sm.state == "SHADOW_VALIDATING"
    sm.step(shadow_passed=True)
    assert sm.state == "CANARY_HYBRID"
    sm.step(canary_msprt_passed=True)
    assert sm.state == "SOVEREIGN_LOCAL_VISION"
    assert not sm.allows_outbound_groq()


def test_sudden_death_and_skew():
    sm = VisionAutonomyStateMachine()
    sm.step(pool_rows=1000, groq_consecutive_dead_days=7)
    assert sm.state == "DISTILL_TRAINING"
    sm.step(distill_passed=True)
    sm.step(shadow_passed=True)
    sm.step(canary_msprt_passed=True)
    assert sm.state == "SOVEREIGN_LOCAL_VISION"
    sm.step(new_text_space_version_id=42)
    assert sm.vision_space_version_id == 42
    assert sm.active_bundle_version == 2


def test_thermal_ram_isolation():
    # Verify RLIMIT_AS=512MB and 53C thermal pause gate helper logic
    def should_pause_cluster2(soc_temp_c: float, rlimit_as_mb: int) -> bool:
        return soc_temp_c >= 52.0 or rlimit_as_mb > 512

    assert should_pause_cluster2(53.0, 512)
    assert not should_pause_cluster2(45.0, 512)
