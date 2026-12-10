"""The model client. One small task per request, short JSON replies, a hard time limit per request, backoff when the
free tier is busy, then the fallback model. Every call is logged for the report."""
import os
import re
import json
import time
import datetime
import threading

MODEL_SETS = {"final": ["gemma-4-31b-it", "gemma-4-26b-a4b-it"],     # gemma-3 models return 404 on the free key
              "dev":   ["gemini-3.5-flash-lite", "gemini-3.8-flash"]}  # Flash-Lite first: far higher free daily limit
MODE_LABELS = {"dev": "Development (Gemini Flash-Lite)", "final": "Final (Gemma 4)"}
BUSY = ["429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "503", "UNAVAILABLE", "504", "DEADLINE",
        "imed out", "imeout", "Connection", "RemoteProtocol"]
BACKOFF = [8, 20, 40]
COOLDOWN_S = 600          # a model out of quota is skipped this long, then tried again (never dropped for good)
# Seconds one request may take. The client sends this to Google as the server's deadline, so a request that runs
# longer is cut off with 504 DEADLINE_EXCEEDED. Gemma on the free tier often needs 60-180 s for a batch request.
REQUEST_TIMEOUT_S = {"dev": 90, "final": 300}
TIME_SCALE = {"dev": 1, "final": 2.5}      # every time limit in the run is stretched by this in Final mode


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def parse_json(text):
    """The first JSON object or list in a reply (tolerates code fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return json.JSONDecoder().raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    return None


class LLM:
    def __init__(self, mode, api_key=None, call_log=None, request_timeout_s=None):
        if mode not in MODEL_SETS:
            raise ValueError(f"mode must be one of {list(MODEL_SETS)}")
        from google import genai
        from google.genai import types
        self._types = types
        self.mode = mode
        self.time_scale = TIME_SCALE.get(mode, 1)
        request_timeout_s = request_timeout_s or REQUEST_TIMEOUT_S.get(mode, 90)
        self.models = list(MODEL_SETS[mode])
        self.live = list(self.models)
        self.resting = {}                 # model -> time it may be tried again (quota exhausted)
        self.current = self.models[0]
        self.no_thinking = set()
        self.calls = call_log if call_log is not None else []
        self._lock = threading.Lock()
        key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("No GOOGLE_API_KEY: add it to Streamlit secrets (or the Colab secrets).")
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=request_timeout_s * 1000, retry_options=types.HttpRetryOptions(attempts=1)))

    def text(self, prompt, label="", agent="", max_seconds=150):
        """One request. Raises RuntimeError if no model answered in time."""
        types = self._types
        max_seconds = max_seconds * getattr(self, "time_scale", 1)
        deadline = time.time() + max_seconds
        t_start, attempts, last = time.time(), 0, ""
        order = sorted(self.live, key=lambda m: (time.time() < self.resting.get(m, 0), m != self.current))
        for k, model in enumerate(order):
            # with a fallback still to try, only short waits here: a busy model gets one quick retry, then the next
            waits = BACKOFF[:1] if k < len(order) - 1 else BACKOFF
            for attempt in range(len(waits) + 1):
                if time.time() > deadline:
                    break
                attempts += 1
                cfg = types.GenerateContentConfig(temperature=0)
                if model.startswith("gemini") and model not in self.no_thinking:
                    cfg.thinking_config = types.ThinkingConfig(thinking_level="LOW")
                try:
                    resp = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                    self.current = model
                    self._log(agent, label, model, True, attempts, t_start)
                    return resp.text or ""
                except Exception as e:
                    last = str(e)
                    if "thinking" in last.lower() and model not in self.no_thinking:
                        self.no_thinking.add(model)
                        continue
                    if "404" in last or "NOT_FOUND" in last:
                        if model in self.live and len(self.live) > 1:
                            self.live.remove(model)       # the model doesn't exist for this key
                        break
                    if "limit: 0" in last:                 # no quota at all for this model right now
                        self.resting[model] = time.time() + COOLDOWN_S
                        break
                    if not any(k in last for k in BUSY):
                        self._log(agent, label, "-", False, attempts, t_start, last)
                        raise RuntimeError(f"Model error: {last[:200]}")
                    wait = waits[attempt] if attempt < len(waits) else None
                    if wait and time.time() + wait < deadline:
                        time.sleep(wait)
                    else:
                        break
        self._log(agent, label, "-", False, attempts, t_start, last)
        raise RuntimeError(f"No model answered within {max_seconds}s ({last[:80]}).")

    def json(self, prompt, label="", agent="", max_seconds=150):
        """Ask for JSON. None if the model is unavailable or the reply isn't JSON, so every caller has a code fallback."""
        try:
            reply = self.text(prompt + "\n\nReply with valid JSON only: no commentary, no markdown.",
                              label=label, agent=agent, max_seconds=max_seconds)
        except RuntimeError:
            return None
        return parse_json(reply)

    def _log(self, agent, label, model, ok, attempts, t_start, error=""):
        with self._lock:
            self.calls.append({"time": now(), "agent": agent, "label": label, "model": model, "ok": ok,
                               "attempts": attempts, "seconds": round(time.time() - t_start, 1),
                               **({"error": error[:200]} if error else {})})
