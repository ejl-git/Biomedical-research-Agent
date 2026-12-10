"""HTTP helpers: one shared session, short timeouts, and a parallel map with a hard time limit.

Every network call in the package goes through get(). Nothing here waits for a person."""
import time
import concurrent.futures as cf
import requests

HEADERS = {"User-Agent": "evidence-agent-student-project/5.0"}
_SESSION = requests.Session()
_SESSION.headers.update(HEADERS)
_POOL_SIZE = 8


def get(url, params=None, timeout=15, tries=2):
    """GET with a connect/read timeout and one quick retry. Returns the response, or None on failure or a real 'no'."""
    for attempt in range(tries):
        try:
            r = _SESSION.get(url, params=params, timeout=(5, timeout))
            if r.status_code == 200:
                return r
            if r.status_code in (400, 404, 422):
                return None                      # a real "no": not worth retrying
        except requests.RequestException:
            pass
        if attempt < tries - 1:
            time.sleep(1)
    return None


def get_json(url, params=None, timeout=15, tries=2):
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
