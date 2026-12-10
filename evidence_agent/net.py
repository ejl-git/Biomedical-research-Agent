"""HTTP helpers: one shared session, short timeouts, and a parallel map with a hard time limit.

Every network call in the package goes through get(). Nothing here waits for a person."""
import time
import concurrent.futures as cf
import requests

import threading
import urllib.parse

HEADERS = {"User-Agent": "evidence-agent-student-project/5.0"}
_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)
_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16))
_POOL_SIZE = 8
# At most this many requests at a time to one host: Europe PMC slows down or refuses bursts, and a broad query
# (one that matches tens of thousands of records) can take 20 seconds or more to answer.
_PER_HOST = {"www.ebi.ac.uk": 4}
_LIMITS, _LIMITS_LOCK = {}, threading.Lock()
FAILURES = []                 # (host, path, reason) of every request that finally failed: shown in the run report
BACKOFF = [2, 6, 12]


def _limit(host):
    with _LIMITS_LOCK:
        if host not in _LIMITS:
            _LIMITS[host] = threading.BoundedSemaphore(_PER_HOST.get(host, 8))
        return _LIMITS[host]


def get(url, params=None, timeout=15, tries=3):
    """GET with a connect/read timeout, retried with back-off on timeouts, 429 and 5xx (honouring Retry-After).
    Returns the response, or None on failure or a real 'no' (400/404/422). Failures are recorded in FAILURES."""
    return _get(url, params, timeout, tries)[0]


def lookup_json(url, params=None, timeout=15, tries=3):
    """(status, data): status is "ok" (data is the JSON), "no" (the service answered: not found) or "failed"
    (it couldn't be reached). Lets a caller tell "not in the database" from "the database didn't answer"."""
    r, status = _get(url, params, timeout, tries)
    if r is None:
        return status, None
    try:
        return "ok", r.json()
    except ValueError:
        return "failed", None


def _get(url, params=None, timeout=15, tries=3):
    host = urllib.parse.urlsplit(url).hostname or ""
    reason = None
    for attempt in range(tries):
        wait = BACKOFF[min(attempt, len(BACKOFF) - 1)]
        try:
            with _limit(host):
                r = _SESSION.get(url, params=params, timeout=(8, timeout))
            if r.status_code == 200:
                return r, "ok"
            if r.status_code in (400, 404, 422):
                return None, "no"                # a real "no": not worth retrying
            reason = f"HTTP {r.status_code}"
            ra = r.headers.get("Retry-After", "")
            wait = min(30, int(ra)) if ra.isdigit() else wait
        except requests.Timeout:
            reason = "timeout"
        except requests.RequestException as e:
            reason = type(e).__name__
        if attempt < tries - 1:
            time.sleep(wait)
    FAILURES.append((host, urllib.parse.urlsplit(url).path[-40:], reason))
    return None, "failed"


def failure_summary(since=0):
    """{'www.ebi.ac.uk': {'timeout': 3, 'HTTP 503': 1}} for the failures recorded after index `since`."""
    out = {}
    for host, _, reason in FAILURES[since:]:
        out.setdefault(host, {}).setdefault(reason, 0)
        out[host][reason] += 1
    return out


def get_json(url, params=None, timeout=15, tries=3):
    r = get(url, params, timeout, tries)
    if r is None:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def parallel(fn, items, deadline_s=30, workers=_POOL_SIZE):
    """fn(item) for every item, in parallel. Returns results in the items' order; an item that failed or wasn't done
    by the deadline gives None. The step never takes much longer than deadline_s."""
    items = list(items)
    if not items:
        return []
    results = [None] * len(items)
    ex = cf.ThreadPoolExecutor(max_workers=min(workers, len(items)))
    futures = {ex.submit(fn, it): i for i, it in enumerate(items)}
    try:
        for fut in cf.as_completed(futures, timeout=deadline_s):
            try:
                results[futures[fut]] = fut.result()
            except Exception:
                results[futures[fut]] = None
    except cf.TimeoutError:
        pass                                     # unfinished items stay None
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return results
