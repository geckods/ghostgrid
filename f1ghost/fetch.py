"""Rate-limited, disk-cached, read-only access to the OpenF1 API.

Each response is stored under a filename equal to the request
(e.g. ``laps?session_key=11361.json``) and is never fetched twice.
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://api.openf1.org/v1/"
DATA_ROOT = Path(os.environ.get("F1GHOST_DATA", "/mnt/data/f1-ghost-pack"))
CACHE = DATA_ROOT / "cache"
MIN_INTERVAL = 2.1  # seconds; free tier allows 3 req/s and 30 req/min

SESSION_ENDPOINTS = ("drivers", "laps", "position", "pit", "weather",
                     "race_control", "session_result")

_last_request = 0.0


def get(request, cache_dir=CACHE):
    """Return the decoded JSON for ``request``, using the cache when possible."""
    global _last_request
    path = Path(cache_dir) / f"{request}.json"
    if path.exists():
        return json.loads(path.read_text())

    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            req = urllib.request.Request(BASE + request,
                                         headers={"User-Agent": "f1ghost/0.1"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = resp.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            print(f"  HTTP {exc.code} for {request}; backing off")
            time.sleep(20 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(10)

    data = json.loads(body)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(body)
    tmp.replace(path)  # never leave a truncated file in the cache
    return data


def session_info(session_key):
    return get(f"sessions?session_key={session_key}")[0]


def fetch_session(session_key, log=print):
    """Download everything the pipeline needs for one session."""
    session_info(session_key)
    for endpoint in SESSION_ENDPOINTS:
        rows = get(f"{endpoint}?session_key={session_key}")
        log(f"{endpoint:15s} {len(rows):7d} records")
    for drv in load(session_key, "drivers"):
        n = drv["driver_number"]
        rows = get(f"location?session_key={session_key}&driver_number={n}")
        log(f"location #{n:<3d} {drv['name_acronym']}  {len(rows):7d} records")


def load(session_key, endpoint):
    return get(f"{endpoint}?session_key={session_key}")


def load_location(session_key, driver_number):
    return get(f"location?session_key={session_key}&driver_number={driver_number}")
