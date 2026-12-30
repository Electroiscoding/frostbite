"""Hardened stdlib-only Groq API client with socket-level kill-switch, budgets, and sanitization."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib, json, os, re, sqlite3, stat, time
import urllib.error, urllib.request

_TEXT_FALLBACKS = ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b")
_VISION_FALLBACKS = ("qwen/qwen3.8-27b",)
_INJECTION_PATTERNS = re.compile(
    r"(https?://\S+|<[^>]+>|ignore\s+previous|system:|assistant:|curl\b|wget\b|rm\s+-rf|constitution)",
    re.IGNORECASE,
)

outbound_calls_attempted: int = 0
_last_call_monotonic: float = 0.0
_models_cache: dict = {"ts": 0.0, "models": []}


@dataclass
class GroqResult:
    ok: bool
    status: str
    data: dict | None = None
    model: str = ""
    http_code: int = 0


def _utc_day(now_ms: int | None = None) -> str:
    ts = (now_ms / 1000.0) if now_ms is not None else time.time()
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def load_groq_key(env_path: str | None = None) -> tuple[str, dict]:
    """Load GROQ_API_KEY / MEDIA_LLM_API_KEY without ever returning or logging raw key in meta."""
    for var in ("GROQ_API_KEY", "MEDIA_LLM_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val, {
                "key_present": True,
                "key_len": len(val),
                "key_sha6": hashlib.sha256(val.encode("utf-8")).hexdigest()[:6],
                "source": f"env:{var}",
            }
    ep = env_path or os.path.expanduser("~/.frostbite.env")
    if os.path.exists(ep):
        try:
            mode = os.stat(ep).st_mode
            if mode & (stat.S_IRGRP | stat.S_IROTH):
                print(f"groq_client: WARN {ep} has group/world read permissions (recommend chmod 600)", flush=True)
            with open(ep, "r", encoding="utf-8") as f:
                vals = {}
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    vals[k.strip()] = v.strip().strip('"').strip("'")
                for var in ("GROQ_API_KEY", "MEDIA_LLM_API_KEY"):
                    if vals.get(var):
                        val = vals[var]
                        return val, {
                            "key_present": True,
                            "key_len": len(val),
                            "key_sha6": hashlib.sha256(val.encode("utf-8")).hexdigest()[:6],
                            "source": f"file:{var}",
                        }
        except OSError:
            pass
    return "", {"key_present": False, "key_len": 0, "key_sha6": "", "source": "none"}


def sanitize_untrusted_text(s: str, max_len: int = 2000) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(s or ""))
    cleaned = re.sub(r"</\s*untrusted_post_data\s*>", "[/tag]", cleaned, flags=re.IGNORECASE)
    return cleaned[:max_len].strip()


def sanitize_output_field(s: str, max_len: int = 48) -> str:
    cleaned = _INJECTION_PATTERNS.sub(" ", str(s or "").lower())
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned).strip("_")
    return cleaned[:max_len]


def sanitize_tags(tags, max_tags: int = 6) -> list[str]:
    if not isinstance(tags, (list, tuple)):
        return []
    out = []
    seen = set()
    for t in tags:
        st = sanitize_output_field(str(t), 28)
        if st and st not in seen:
            seen.add(st)
            out.append(st)
        if len(out) >= max_tags:
            break
    return out


def _ensure_ledger(con: sqlite3.Connection) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS groq_usage_ledger ("
        "day_utc TEXT NOT NULL, purpose TEXT NOT NULL, calls INTEGER NOT NULL DEFAULT 0,"
        "errors INTEGER NOT NULL DEFAULT 0, consecutive_errors INTEGER NOT NULL DEFAULT 0,"
        "cooldown_until_ms INTEGER NOT NULL DEFAULT 0, active_model TEXT DEFAULT '',"
        "PRIMARY KEY (day_utc, purpose))"
    )


def get_budget_status(con: sqlite3.Connection, purpose: str, default_cap: int) -> dict:
    _ensure_ledger(con)
    day = _utc_day()
    row = con.execute(
        "SELECT calls, errors, consecutive_errors, cooldown_until_ms, COALESCE(active_model,'') "
        "FROM groq_usage_ledger WHERE day_utc=? AND purpose=?",
        (day, purpose),
    ).fetchone()
    calls, errs, consec, cd_until, model = row if row else (0, 0, 0, 0, "")
    now_ms = int(time.time() * 1000)
    return {
        "day_utc": day,
        "purpose": purpose,
        "calls_today": int(calls),
        "cap": int(default_cap),
        "errors": int(errs),
        "consecutive_errors": int(consec),
        "cooldown_active": bool(cd_until and now_ms < int(cd_until)),
        "cooldown_until_ms": int(cd_until),
        "active_model": str(model),
    }


def _record_ledger(con: sqlite3.Connection, purpose: str, ok: bool, model: str = "", cooldown_ms: int = 0) -> None:
    _ensure_ledger(con)
    day = _utc_day()
    row = con.execute(
        "SELECT calls, errors, consecutive_errors, cooldown_until_ms FROM groq_usage_ledger WHERE day_utc=? AND purpose=?",
        (day, purpose),
    ).fetchone()
    calls, errs, consec, cd_until = row if row else (0, 0, 0, 0)
    calls += 1
    if ok:
        consec = 0
        cd_until = 0
    else:
        errs += 1
        consec += 1
        if cooldown_ms > 0:
            cd_until = max(cd_until, int(time.time() * 1000) + cooldown_ms)
    con.execute(
        "INSERT INTO groq_usage_ledger(day_utc, purpose, calls, errors, consecutive_errors, cooldown_until_ms, active_model) "
        "VALUES(?,?,?,?,?,?,?) ON CONFLICT(day_utc, purpose) DO UPDATE SET "
        "calls=excluded.calls, errors=excluded.errors, consecutive_errors=excluded.consecutive_errors, "
        "cooldown_until_ms=excluded.cooldown_until_ms, active_model=CASE WHEN excluded.active_model!='' THEN excluded.active_model ELSE active_model END",
        (day, purpose, calls, errs, consec, cd_until, model),
    )


def _discover_models(base_url: str, api_key: str) -> list[str]:
    now = time.time()
    if _models_cache["models"] and (now - _models_cache["ts"]) < 86400:
        return list(_models_cache["models"])
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            d = json.loads(r.read().decode("utf-8"))
            ids = [x.get("id", "") for x in d.get("data", []) if x.get("id") and "whisper" not in x.get("id", "").lower()]
            if ids:
                _models_cache["ts"] = now
                _models_cache["models"] = ids
                return ids
    except Exception:
        pass
    return []


def _parse_strict_json(raw: str) -> dict | None:
    s = str(raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{[\s\S]*\}", s)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def call_groq_json(
    con: sqlite3.Connection,
    purpose: str,
    messages: list[dict],
    api_retired: bool = False,
    max_tokens: int = 180,
    allowed_buckets: set[str] | None = None,
    transport=None,
) -> GroqResult:
    """Invoke Groq Chat Completions with hard api_retired kill-switch, budget, pacing & model fallback."""
    global outbound_calls_attempted, _last_call_monotonic
    if api_retired:
        return GroqResult(ok=False, status="api_retired")

    api_key, _ = load_groq_key()
    if not api_key:
        return GroqResult(ok=False, status="no_key")

    cap = int(os.environ.get("GROQ_TEXT_DAILY_CAP" if purpose == "text" else "GROQ_VISION_DAILY_CAP", "200" if purpose == "text" else "100"))
    st = get_budget_status(con, purpose, cap)
    if st["calls_today"] >= st["cap"]:
        return GroqResult(ok=False, status="daily_cap_reached")
    if st["cooldown_active"]:
        return GroqResult(ok=False, status="cooldown")

    base_url = os.environ.get("GROQ_BASE_URL", os.environ.get("MEDIA_LLM_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
    env_model = os.environ.get("GROQ_TEXT_MODEL" if purpose == "text" else "GROQ_VISION_MODEL", "").strip()
    defaults = _TEXT_FALLBACKS if purpose == "text" else _VISION_FALLBACKS
    candidates = ([env_model] if env_model else []) + [m for m in defaults if m != env_model]
    if st["active_model"] and st["active_model"] not in candidates:
        candidates.insert(0, st["active_model"])

    min_interval = float(os.environ.get("GROQ_MIN_INTERVAL_S", "2.5"))
    if transport is None and min_interval > 0:
        elapsed = time.monotonic() - _last_call_monotonic
        if elapsed < min_interval:
            time.sleep(min(min_interval - elapsed, 3.0))

    def _do_post(model_name: str):
        global outbound_calls_attempted, _last_call_monotonic
        outbound_calls_attempted += 1
        _last_call_monotonic = time.monotonic()
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if transport is not None:
            return transport(f"{base_url}/chat/completions", payload, api_key)
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as r:
                return r.status, {}, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="ignore")
            return he.code, dict(he.headers or {}), {"error": err_body}
        except Exception as exc:
            return 0, {}, {"error": str(exc)}

    tried = set()
    idx = 0
    while idx < len(candidates):
        model_name = candidates[idx]
        idx += 1
        if model_name in tried:
            continue
        tried.add(model_name)

        code, hdrs, body = 0, {}, {}
        for attempt in range(3):
            code, hdrs, body = _do_post(model_name)
            if code in (429, 502, 503, 504) and attempt < 2:
                ra = 1.0
                try:
                    ra = min(30.0, max(0.5, float(hdrs.get("Retry-After", "1.5"))))
                except ValueError:
                    ra = 1.5
                if transport is None:
                    time.sleep(ra)
                continue
            break

        if code == 200 and isinstance(body, dict):
            raw_content = (((body.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
            parsed = _parse_strict_json(raw_content)
            if not parsed:
                _record_ledger(con, purpose, ok=False, model=model_name)
                return GroqResult(ok=False, status="malformed_json", http_code=200, model=model_name)
            if allowed_buckets is not None:
                slug = str(parsed.get("topic_bucket", "")).strip().lower()
                if slug not in allowed_buckets:
                    _record_ledger(con, purpose, ok=False, model=model_name)
                    return GroqResult(ok=False, status="invalid_bucket", http_code=200, model=model_name)
            for num_k in ("confidence", "rage_bait_score", "fact_density_score"):
                if num_k in parsed:
                    try:
                        parsed[num_k] = max(0.0, min(1.0, float(parsed[num_k])))
                    except (TypeError, ValueError):
                        parsed[num_k] = 0.5
            if "subtopic_slug" in parsed:
                parsed["subtopic_slug"] = sanitize_output_field(parsed["subtopic_slug"], 48)
            if "canonical_tags" in parsed:
                parsed["canonical_tags"] = sanitize_tags(parsed["canonical_tags"], 6)
            _record_ledger(con, purpose, ok=True, model=model_name)
            return GroqResult(ok=True, status="ok", data=parsed, model=model_name, http_code=200)

        err_txt = json.dumps(body).lower()
        if code in (401, 403):
            new_consec = st["consecutive_errors"] + 1
            cd = 6 * 3600 * 1000 if new_consec >= 5 else 0
            _record_ledger(con, purpose, ok=False, cooldown_ms=cd)
            return GroqResult(ok=False, status="bad_key", http_code=code)

        if code == 404 or (code == 400 and any(tok in err_txt for tok in ("model_not_found", "decommissioned", "does not exist"))):
            if idx >= len(candidates) and transport is None:
                for dm in _discover_models(base_url, api_key):
                    if dm not in tried:
                        candidates.append(dm)
            continue

        new_consec = st["consecutive_errors"] + 1
        cd = 6 * 3600 * 1000 if new_consec >= 10 else 0
        _record_ledger(con, purpose, ok=False, cooldown_ms=cd)
        return GroqResult(ok=False, status=f"http_{code}" if code else "network_error", http_code=code, model=model_name)

    _record_ledger(con, purpose, ok=False, cooldown_ms=6 * 3600 * 1000)
    return GroqResult(ok=False, status="no_compatible_model", http_code=404)


def call_groq_vision_json(
    con: sqlite3.Connection,
    prompt_text: str,
    image_urls: list[str],
    api_retired: bool = False,
    max_tokens: int = 192,
    allowed_buckets: set[str] | None = None,
    transport=None,
) -> GroqResult:
    """Multimodal Groq vision JSON call supporting up to 3 image URLs/data-URIs (<= 20 MB each)."""
    valid_imgs: list[str] = []
    for u in (image_urls or [])[:3]:
        if isinstance(u, str) and u.strip() and len(u.encode("utf-8")) <= 20 * 1024 * 1024:
            valid_imgs.append(u.strip())
    if not valid_imgs:
        return GroqResult(ok=False, status="no_images")
    content = [{"type": "text", "text": prompt_text}] + [
        {"type": "image_url", "image_url": {"url": u}} for u in valid_imgs
    ]
    msgs = [
        {"role": "system", "content": "Return strict JSON with keys: topic_bucket, subtopic_slug, canonical_tags, caption, confidence."},
        {"role": "user", "content": content},
    ]
    return call_groq_json(
        con, "vision", msgs, api_retired=api_retired,
        max_tokens=max_tokens, allowed_buckets=allowed_buckets, transport=transport,
    )
