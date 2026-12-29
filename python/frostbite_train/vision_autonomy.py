"""Autonomous Frost-Vision micro-CNN, vision_distill_pool, and 6-stage Groq self-retirement."""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frostbite_core.fbm_bundle import FLAG_ALIGNED_64B, FLAG_INT8_SYM, encode_fbm_bundle
from frostbite_train.media_groq import compute_phash64, hamming64
from frostbite_train.models import quantize_sym_int8


def compute_image_stats32(rgb_64x64: np.ndarray) -> np.ndarray:
    """Deterministic 32-d image stats: 16-bin luma + 12-bin hue/sat + 4-d Sobel edge/contrast."""
    img = rgb_64x64.astype(np.float32) / 255.0
    luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    hist_l, _ = np.histogram(luma, bins=16, range=(0.0, 1.0))
    hist_l = hist_l.astype(np.float32) / max(float(hist_l.sum()), 1.0)

    cmax = img.max(axis=2)
    cmin = img.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    hist_s, _ = np.histogram(sat, bins=12, range=(0.0, 1.0))
    hist_s = hist_s.astype(np.float32) / max(float(hist_s.sum()), 1.0)

    gx = np.abs(luma[:, 1:] - luma[:, :-1])
    gy = np.abs(luma[1:, :] - luma[:-1, :])
    edge_stats = np.array(
        [float(gx.mean()), float(gy.mean()), float(luma.std()), float(sat.mean())],
        dtype=np.float32,
    )
    return np.concatenate([hist_l, hist_s, edge_stats], axis=0)


class _DWSepBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=1, groups=in_c, bias=True)
        self.pw = nn.Conv2d(in_c, out_c, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.pw(self.dw(x)))


class FrostVisionNet(nn.Module):
    """Depthwise-separable micro-CNN (~94K params) + 32-d image stats -> S^63 + 3 aux heads."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=True)
        self.s1 = _DWSepBlock(24, 48, stride=2)
        self.s2 = _DWSepBlock(48, 96, stride=2)
        self.s3 = _DWSepBlock(96, 160, stride=2)
        self.s4 = _DWSepBlock(160, 192, stride=1)
        self.fc1 = nn.Linear(224, 128, bias=False)
        self.ln = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 64, bias=False)
        self.head_style = nn.Linear(64, 10)
        self.head_arousal = nn.Linear(64, 6)
        self.head_bait = nn.Linear(64, 1)

    def forward(self, rgb: torch.Tensor, stats32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.silu(self.stem(rgb))
        x = self.s4(self.s3(self.s2(self.s1(x))))
        gap = x.mean(dim=(2, 3))
        feat = torch.cat([gap, stats32], dim=-1)
        h = self.ln(F.silu(self.fc1(feat)))
        v = F.normalize(self.fc2(h), p=2, dim=-1)
        return v, self.head_style(v), self.head_arousal(v), self.head_bait(v).squeeze(-1)

    def export_fbm(self, space_version_id: int) -> bytes:
        tensors = {}
        for name, p in self.named_parameters():
            if p.ndim >= 2:
                arr = p.detach().cpu().numpy().astype(np.float32).reshape(p.shape[0], -1)
                q, sc = quantize_sym_int8(torch.from_numpy(arr))
                tensors[name] = (q.reshape(p.shape), sc)
            else:
                tensors[name] = (p.detach().cpu().numpy().astype(np.float32), None)
        return encode_fbm_bundle(
            tensors=tensors,
            model_kind=5,
            space_version_id=space_version_id,
            flags=FLAG_INT8_SYM | FLAG_ALIGNED_64B,
        )


def fuse_vision_and_caption(v_vis: np.ndarray, v_cap: np.ndarray, caption_len: int) -> np.ndarray:
    w_vis = 0.50 if caption_len < 15 else 0.30
    v = (1.0 - w_vis) * v_cap + w_vis * v_vis
    norm = float(np.linalg.norm(v))
    return (v / norm) if norm > 1e-12 else v


class VisionDistillPool:
    """Flash-bounded 6,000-row distill pool with pHash>4 dedup, class-balanced eviction, OCR flip safety & RTBF."""

    def __init__(self, conn: sqlite3.Connection, max_rows: int = 6000):
        self.conn = conn
        self.max_rows = max_rows
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS vision_distill_pool (
                post_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                phash_primary INTEGER NOT NULL,
                thumb_blob BLOB NOT NULL,
                canonical_json TEXT NOT NULL,
                has_ocr_text INTEGER NOT NULL,
                visual_style_id INTEGER NOT NULL,
                arousal_cue_id INTEGER NOT NULL,
                bait_flag INTEGER NOT NULL,
                teacher_model TEXT NOT NULL,
                split_bucket TEXT NOT NULL,
                created_ts INTEGER NOT NULL
            )"""
        )
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM vision_distill_pool").fetchone()[0])

    def add(
        self,
        post_id: str,
        user_id: str,
        rgb_64x64: np.ndarray,
        thumb_blob: bytes,
        canonical_json: str,
        has_ocr_text: int,
        visual_style_id: int,
        arousal_cue_id: int,
        bait_flag: int,
        teacher_model: str = "qwen3.8-27b",
        split_bucket: str = "train",
        created_ts: Optional[int] = None,
    ) -> bool:
        phash = compute_phash64(rgb_64x64)
        phash_s = phash - (1 << 64) if phash >= (1 << 63) else phash
        for (existing_p,) in self.conn.execute("SELECT phash_primary FROM vision_distill_pool").fetchall():
            if hamming64(int(existing_p) & 0xFFFFFFFFFFFFFFFF, phash) <= 4:
                return False

        if self.count() >= self.max_rows:
            # Evict oldest row from most over-represented visual_style_id
            top_style = self.conn.execute(
                "SELECT visual_style_id FROM vision_distill_pool GROUP BY visual_style_id ORDER BY COUNT(*) DESC LIMIT 1"
            ).fetchone()[0]
            victim = self.conn.execute(
                "SELECT post_id FROM vision_distill_pool WHERE visual_style_id = ? ORDER BY created_ts ASC LIMIT 1",
                (top_style,),
            ).fetchone()[0]
            self.conn.execute("DELETE FROM vision_distill_pool WHERE post_id = ?", (victim,))

        ts = int(created_ts if created_ts is not None else time.time())
        self.conn.execute(
            """INSERT OR REPLACE INTO vision_distill_pool
               (post_id, user_id, phash_primary, thumb_blob, canonical_json, has_ocr_text,
                visual_style_id, arousal_cue_id, bait_flag, teacher_model, split_bucket, created_ts)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (post_id, user_id, phash_s, thumb_blob[:4096], canonical_json, has_ocr_text,
             visual_style_id, arousal_cue_id, bait_flag, teacher_model, split_bucket, ts),
        )
        self.conn.commit()
        return True

    def purge_user(self, user_id: str) -> None:
        self.conn.execute("DELETE FROM vision_distill_pool WHERE user_id = ?", (user_id,))
        self.conn.commit()

    @staticmethod
    def allow_horizontal_flip(has_ocr_text: int) -> bool:
        return int(has_ocr_text) == 0


class VisionAutonomyStateMachine:
    """6-stage Groq self-retirement state machine."""

    STAGES = (
        "GROQ_ACTIVE_COLLECTING",
        "DISTILL_TRAINING",
        "SHADOW_VALIDATING",
        "CANARY_HYBRID",
        "SOVEREIGN_LOCAL_VISION",
        "SOVEREIGN_DRIFT_WATCH",
    )

    def __init__(self):
        self.state = "GROQ_ACTIVE_COLLECTING"
        self.active_bundle_version = 1
        self.text_space_version_id = 1
        self.vision_space_version_id = 1

    def step(
        self,
        pool_rows: int = 0,
        classes_with_60: int = 0,
        groq_active_days: int = 0,
        groq_consecutive_dead_days: int = 0,
        distill_passed: bool = False,
        shadow_passed: bool = False,
        canary_msprt_passed: bool = False,
        psi_drift: float = 0.0,
        cos_drop_pct: float = 0.0,
        new_text_space_version_id: Optional[int] = None,
    ) -> str:
        if new_text_space_version_id is not None and new_text_space_version_id != self.text_space_version_id:
            self.text_space_version_id = new_text_space_version_id
            self.vision_space_version_id = new_text_space_version_id
            self.active_bundle_version += 1

        if self.state == "GROQ_ACTIVE_COLLECTING":
            normal_ready = pool_rows >= 3000 and classes_with_60 >= 6 and groq_active_days >= 3
            emergency_ready = groq_consecutive_dead_days >= 7 and pool_rows >= 1000
            if normal_ready or emergency_ready:
                self.state = "DISTILL_TRAINING"
        elif self.state == "DISTILL_TRAINING" and distill_passed:
            self.state = "SHADOW_VALIDATING"
        elif self.state == "SHADOW_VALIDATING" and shadow_passed:
            self.state = "CANARY_HYBRID"
        elif self.state == "CANARY_HYBRID" and canary_msprt_passed:
            self.state = "SOVEREIGN_LOCAL_VISION"
        elif self.state == "SOVEREIGN_LOCAL_VISION" and (psi_drift > 0.15 or cos_drop_pct > 0.20):
            self.state = "SOVEREIGN_DRIFT_WATCH"
        return self.state

    def allows_outbound_groq(self) -> bool:
        return self.state in ("GROQ_ACTIVE_COLLECTING", "DISTILL_TRAINING", "SHADOW_VALIDATING", "CANARY_HYBRID")
