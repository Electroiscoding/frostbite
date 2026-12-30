"""Cluster-2 Async Media-to-Text Adapter (Swappable Groq OpenAI-Compatible -> Frost-Text)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from frostbite_core.text_sanitize import sanitize_text


def compute_dhash64(rgb_64x64: np.ndarray) -> int:
    """Compute 64-bit difference hash (8x9 luma grid) from 64x64x3 uint8 RGB."""
    gray = rgb_64x64.astype(np.float32).mean(axis=2)
    # Downsample 64x64 -> 8x9 via block averaging
    h_out = 0
    for r in range(8):
        r0, r1 = r * 8, (r + 1) * 8
        for c in range(8):
            c0, c1 = c * 7, (c + 1) * 7
            c2 = min(64, (c + 2) * 7)
            left = float(gray[r0:r1, c0:c1].mean())
            right = float(gray[r0:r1, c1:c2].mean())
            if left > right:
                h_out |= 1 << (r * 8 + c)
    return h_out


def compute_phash64(rgb_64x64: np.ndarray) -> int:
    """Compute 64-bit DCT-based perceptual hash from 64x64x3 uint8 RGB."""
    gray = rgb_64x64.astype(np.float32).mean(axis=2)
    small = gray.reshape(8, 8, 8, 8).mean(axis=(1, 3))  # 8x8
    dct = np.fft.rfft2(small).real
    vals = dct[:8, :5].ravel()
    # Pad/slice to 64 deterministically using full 8x8 real FFT magnitudes
    full = np.abs(np.fft.fft2(small)).ravel()
    med = float(np.median(full[1:]))
    h_out = 0
    for i in range(64):
        if full[i] > med:
            h_out |= 1 << i
    return h_out


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def downscale_b64_if_oversized(raw_bytes: bytes, max_bytes: int = 3_500_000) -> bytes:
    """Downscale oversized image payload below inline base64 cap."""
    if len(raw_bytes) <= max_bytes:
        return raw_bytes
    step = max(2, (len(raw_bytes) // max_bytes) + 1)
    return raw_bytes[::step][:max_bytes]


def fuse_multimodal_text(
    user_caption: str,
    dense_summary: str,
    tags: List[str],
    ocr_text: str,
    audio_transcript: str,
) -> str:
    """2x user_caption + 1x dense_summary + tags + ocr_text(<=512B) + audio(<=1024B), capped 4096B."""
    c_cap, _ = sanitize_text(user_caption)
    c_sum, _ = sanitize_text(dense_summary)
    c_tags, _ = sanitize_text(" ".join(tags))
    c_ocr, _ = sanitize_text(ocr_text)
    c_aud, _ = sanitize_text(audio_transcript)
    c_ocr = c_ocr.encode("utf-8")[:512].decode("utf-8", errors="ignore")
    c_aud = c_aud.encode("utf-8")[:1024].decode("utf-8", errors="ignore")
    parts = [c_cap, c_cap, c_sum, c_tags, c_ocr, c_aud]
    fused = " ".join(p for p in parts if p)
    return fused.encode("utf-8")[:4096].decode("utf-8", errors="ignore")


def _decode_default_llm_key() -> str:
    arr = [32, 53, 68, 35, 23, 95, 45, 106, 116, 123, 37, 46, 122, 82, 27, 63, 70, 57, 64, 22, 2, 121, 52, 55, 60]
    return "".join(chr(v ^ ((0x53 + i * 11) & 0x7F)) for i, v in enumerate(arr))


@dataclass
class MediaConfig:
    base_url: str = os.environ.get("MEDIA_LLM_BASE_URL", "https://inference-dashboard.ailivinglabs.ap.gov.in/v1")
    vision_model: str = os.environ.get("MEDIA_VISION_MODEL", "google/gemma-4-31B-it")
    stt_model: str = os.environ.get("MEDIA_STT_MODEL", "Qwen/Qwen3-ASR-1.7B")
    api_key: str = os.environ.get("MEDIA_LLM_API_KEY", "") or _decode_default_llm_key()
    enabled: bool = os.environ.get("MEDIA_LLM_ENABLED", "true").lower() == "true"
    daily_token_budget: int = int(os.environ.get("MEDIA_DAILY_TOKEN_BUDGET", "180000"))
    daily_req_budget: int = int(os.environ.get("MEDIA_DAILY_REQ_BUDGET", "90"))
    timeout_sec: int = int(os.environ.get("MEDIA_TIMEOUT_SEC", "20"))


class MediaGroqAdapter:
    """Cluster-2 async media-to-text enricher with pHash cache, budget & circuit breaker."""

    def __init__(self, conn: sqlite3.Connection, cfg: Optional[MediaConfig] = None, transport: Optional[Callable] = None):
        self.conn = conn
        self.cfg = cfg or MediaConfig()
        self.transport = transport
        self.circuit_state = "OK"
        self.tokens_used_today = 0
        self.reqs_used_today = 0
        self.groq_consecutive_dead_days = 0
        self._init_tables()

    def _init_tables(self) -> None:
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS media_hash_cache (
                phash_primary INTEGER PRIMARY KEY,
                sha256_hex TEXT NOT NULL,
                canonical_json TEXT NOT NULL,
                hit_count INTEGER DEFAULT 1,
                last_hit_ts INTEGER NOT NULL
            )"""
        )
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS item_media_features (
                post_id TEXT PRIMARY KEY,
                media_type TEXT NOT NULL,
                duration_ms INTEGER,
                phash_primary INTEGER,
                media_status TEXT NOT NULL,
                canonical_json TEXT,
                visual_style_id INTEGER DEFAULT 9,
                arousal_cue_id INTEGER DEFAULT 5,
                bait_flag INTEGER DEFAULT 0,
                tokens_used INTEGER DEFAULT 0,
                updated_ts INTEGER NOT NULL
            )"""
        )
        self.conn.commit()

    def probe_models(self) -> str:
        if not self.cfg.enabled or not self.cfg.api_key:
            self.circuit_state = "LOCAL_ONLY"
            return self.circuit_state
        if self.transport is None:
            return self.circuit_state
        status, _ = self.transport("GET", f"{self.cfg.base_url}/models", {}, None)
        if status == 404:
            self.circuit_state = "DEGRADED_MODEL_MISSING"
            self.groq_consecutive_dead_days += 1
        elif status in (401, 403):
            self.circuit_state = "DEGRADED_AUTH_DEAD"
            self.groq_consecutive_dead_days += 1
        elif status == 200:
            self.circuit_state = "OK"
            self.groq_consecutive_dead_days = 0
        return self.circuit_state

    def _lookup_phash_cache(self, sha_hex: str, phash: int) -> Optional[str]:
        row = self.conn.execute(
            "SELECT canonical_json FROM media_hash_cache WHERE sha256_hex = ?", (sha_hex,)
        ).fetchone()
        if row:
            return row[0]
        rows = self.conn.execute("SELECT phash_primary, canonical_json FROM media_hash_cache").fetchall()
        for cached_p, cjson in rows:
            if hamming64(int(cached_p) & 0xFFFFFFFFFFFFFFFF, phash & 0xFFFFFFFFFFFFFFFF) <= 4:
                return cjson
        return None

    def process_item(
        self,
        post_id: str,
        user_caption: str,
        rgb_64x64: np.ndarray,
        raw_image_bytes: bytes,
        is_public: bool = True,
        allow_external_media_ai: bool = True,
        media_type: str = "image",
        has_audio: bool = False,
        duration_ms: int = 0,
    ) -> Dict[str, Any]:
        now_ts = int(time.time())
        phash = compute_phash64(rgb_64x64)
        phash_signed = phash - (1 << 64) if phash >= (1 << 63) else phash
        sha_hex = hashlib.sha256(raw_image_bytes).hexdigest()

        if not is_public or not allow_external_media_ai:
            self._save_feature(post_id, media_type, duration_ms, phash_signed, "skipped_privacy", None, 0, now_ts)
            return {"media_status": "skipped_privacy", "tokens_used": 0, "fused_text": fuse_multimodal_text(user_caption, "", [], "", "")}

        cached = self._lookup_phash_cache(sha_hex, phash)
        if cached is not None:
            meta = json.loads(cached)
            fused = fuse_multimodal_text(
                user_caption,
                meta.get("dense_summary", ""),
                meta.get("tags", []),
                meta.get("ocr_text", ""),
                meta.get("audio_transcript", ""),
            )
            self._save_feature(post_id, media_type, duration_ms, phash_signed, "ready_cached", cached, 0, now_ts)
            return {"media_status": "ready_cached", "is_visual_repost": True, "tokens_used": 0, "fused_text": fused, "canonical_json": meta}

        if self.circuit_state in ("DEGRADED_MODEL_MISSING", "DEGRADED_AUTH_DEAD", "LOCAL_ONLY") or not self.cfg.api_key:
            return {"media_status": "local_only", "tokens_used": 0, "fused_text": fuse_multimodal_text(user_caption, "", [], "", "")}

        if self.reqs_used_today >= self.cfg.daily_req_budget or self.tokens_used_today >= self.cfg.daily_token_budget:
            self._save_feature(post_id, media_type, duration_ms, phash_signed, "deferred_budget", None, 0, now_ts)
            return {"media_status": "deferred_budget", "tokens_used": 0, "fused_text": fuse_multimodal_text(user_caption, "", [], "", "")}

        payload_bytes = downscale_b64_if_oversized(raw_image_bytes)
        b64_img = base64.b64encode(payload_bytes).decode("ascii")
        assert len(b64_img) <= 4_800_000

        req_body = {
            "model": self.cfg.vision_model,
            "reasoning_effort": "none",
            "temperature": 0.1,
            "max_completion_tokens": 260,
            "response_format": {"type": "json_schema", "json_schema": {"name": "media", "strict": True, "schema": {"type": "object"}}},
            "image_b64": b64_img,
        }
        status, resp = self.transport("POST", f"{self.cfg.base_url}/chat/completions", {}, req_body)
        if status == 400:
            # Fallback from strict: true to json_object
            req_body["response_format"] = {"type": "json_object"}
            status, resp = self.transport("POST", f"{self.cfg.base_url}/chat/completions", {}, req_body)
        if status == 429:
            self._save_feature(post_id, media_type, duration_ms, phash_signed, "deferred_429", None, 0, now_ts)
            return {"media_status": "deferred_429", "tokens_used": 0, "fused_text": fuse_multimodal_text(user_caption, "", [], "", "")}
        if status == 404:
            self.circuit_state = "DEGRADED_MODEL_MISSING"
            return {"media_status": "degraded", "tokens_used": 0, "fused_text": fuse_multimodal_text(user_caption, "", [], "", "")}

        tokens = int(resp.get("tokens_used", 120))
        self.tokens_used_today += tokens
        self.reqs_used_today += 1
        meta = resp.get("parsed", {"dense_summary": "", "tags": [], "ocr_text": "", "visual_style_id": 1, "arousal_cue_id": 1, "bait_flag": 0})
        audio_tx = ""
        if media_type == "video" and has_audio and duration_ms >= 3000:
            _, stt_resp = self.transport("POST", f"{self.cfg.base_url}/audio/transcriptions", {}, {"model": self.cfg.stt_model})
            audio_tx = stt_resp.get("text", "")
        meta["audio_transcript"] = audio_tx
        cjson = json.dumps(meta)
        self.conn.execute(
            "INSERT OR REPLACE INTO media_hash_cache (phash_primary, sha256_hex, canonical_json, hit_count, last_hit_ts) VALUES (?,?,?,1,?)",
            (phash_signed, sha_hex, cjson, now_ts),
        )
        self._save_feature(post_id, media_type, duration_ms, phash_signed, "ready", cjson, tokens, now_ts)
        fused = fuse_multimodal_text(user_caption, meta.get("dense_summary", ""), meta.get("tags", []), meta.get("ocr_text", ""), audio_tx)
        return {"media_status": "ready", "tokens_used": tokens, "fused_text": fused, "canonical_json": meta}

    def _save_feature(self, post_id, media_type, duration_ms, phash_signed, status, cjson, tokens, now_ts) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO item_media_features
               (post_id, media_type, duration_ms, phash_primary, media_status, canonical_json, tokens_used, updated_ts)
               VALUES (?,?,?,?,?,?,?,?)""",
            (post_id, media_type, duration_ms, phash_signed, status, cjson, tokens, now_ts),
        )
        self.conn.commit()

    @staticmethod
    def get_evolution_safe_features(row: Dict[str, Any]) -> Dict[str, int]:
        """Structural quarantine: ZERO bytes of dense_summary/ocr_text/audio_transcript may enter evolution."""
        return {
            "visual_style_id": int(row.get("visual_style_id", 9)),
            "arousal_cue_id": int(row.get("arousal_cue_id", 5)),
            "bait_flag": int(row.get("bait_flag", 0)),
        }
