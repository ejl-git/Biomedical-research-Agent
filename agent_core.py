"""Hymecromone evidence agent: the agents and checks from the notebook, packaged for the Space."""
import os
# ---- settings (from notebook cell 2) ----
DRUG = "hymecromone"

# ---------- THE BRIEF: the questions you've been asked to answer (add more later, e.g. pharmacokinetics) ----------
QUESTIONS = {
    "adverse_events": "What adverse events or side effects have been reported in people given hymecromone?",
    "dosing":         "What doses, routes and regimens of hymecromone have been given to people?",
}

# Names the Scout searches with (English, chemical, Italian/French and trade names)
NAMES = ["hymecromone", "4-methylumbelliferone", "7-hydroxy-4-methylcoumarin", "beta-methylumbelliferone",
         "imecromone", "hymécromone", "Cantabiline", "Himecol"]
LANGUAGES = {"eng": "English", "ita": "Italian", "fre": "French", "ger": "German", "spa": "Spanish"}
ERAS = [(1900, 1969, "1950s-60s"), (1970, 1994, "1970-94"), (1995, 2019, "1995-2019"), (2020, 2100, "2020+ (COVID era)")]

# ---------- MODEL SWITCH ----------
# "dev"   = fast Gemini Flash models on the same API key, for building and testing
# "final" = Gemma 4, for the run you submit (the report checks that no other model answered)
MODEL_MODE = os.environ.get("MODEL_MODE", "dev")   # Space variable: "dev" (Flash-Lite) or "final" (Gemma)
MODEL_SETS = {"final": ["gemma-4-31b-it", "gemma-4-26b-a4b-it"],     # gemma-3 models return 404 on the free key
              "dev":   ["gemini-3.5-flash-lite", "gemini-3.8-flash"]}  # Flash-Lite first: far higher free daily limit
MODELS = MODEL_SETS[MODEL_MODE]

CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "student@ucdconnect.ie")   # Unpaywall needs a real-looking email (no account needed)

# ---------- Run control ----------
RUN_NAME = "hymecromone_v4"   # one saved run per name and mode
SAVE_TO_DRIVE = True          # saves progress and the PDF library to Google Drive
START_FRESH = False           # True = ignore any saved run with this name
RERUN = set()                 # e.g. {"triage"} to redo a stage
AUTO_APPROVE = False          # True = skip the approval prompt for library requests (demo runs only)

# ---------- Size of the run (small = fast; raise these when the design is settled) ----------
TRIAGE_CAP = 40               # papers the Triage agent looks at (about 1 model call per 10 papers)
TRIAGE_BATCH = 10
MIN_FOREIGN = 8               # at least this many non-English papers in the triage set (if the Scout found them)
READ_CAP = 8                  # papers the Reader reads in depth (1 model call each)
SEARCH_PAGE_SIZE = 25         # results per Europe PMC search
ENRICH_MAX = 20               # reference-list papers to look up abstracts for
ENRICH_BUDGET_S = 90          # stop looking up abstracts after this many seconds
PASSAGE_CHARS = 3500          # max characters of each paper the Reader sees
ENABLE_OCR = False            # True = OCR scanned PDFs dropped in the inbox (installs Tesseract; slow)
OCR_MAX_PAGES = 8
OVERLAP_THRESHOLD = 0.70      # a quote must share 70% of its words with 1-3 consecutive sentences of its paper
REQUEST_TIMEOUT_S = 90
MAX_SECONDS_PER_CALL = 180


# ---- core for the Hugging Face Space (replaces notebook cell 3: no Colab, no Drive) ----
import os, time, json, re, textwrap, datetime, hashlib, html
from google import genai
from google.genai import types
import pandas as pd

def now():
    return datetime.datetime.now().isoformat(timespec="seconds")

# Persistent storage (/data) if the Space has it; otherwise a local folder (reset when the Space restarts)
OUT_DIR = "/data/run" if os.path.isdir("/data") and os.access("/data", os.W_OK) else "run"
os.makedirs(OUT_DIR, exist_ok=True)
STATE_FILE = f"{OUT_DIR}/state.json"
SEED_FILE = "state.json"                     # optional: your Colab run's state.json uploaded next to app.py
LIBRARY_DIR = f"{OUT_DIR}/library"
INBOX_DIR = f"{LIBRARY_DIR}/inbox"
os.makedirs(INBOX_DIR, exist_ok=True)


# ---- from notebook 03_core.py ----
import os, time, json, re, textwrap, datetime, hashlib

from google import genai

from google.genai import types

def now():
    return datetime.datetime.now().isoformat(timespec="seconds")

STATE_FILE = f"{OUT_DIR}/state.json"

LIBRARY_DIR = f"{OUT_DIR}/library"

INBOX_DIR = f"{LIBRARY_DIR}/inbox"

def new_state():
    return {"meta": {"run": RUN_NAME, "mode": MODEL_MODE, "models": MODELS, "questions": QUESTIONS, "created": now()},
            "done": [],              # finished stages
            "records": {},           # every paper the Scout found, by id
            "coverage": [],          # the orchestrator's era x language coverage checks
            "triage": {},            # Triage agent's decision per paper
            "library": {},           # Librarian: what was fetched, queued or requested, per paper
            "outbox": [],            # library requests waiting for / given approval
            "translation_queue": [], # relevant non-English papers for an expert translator
            "inbox": {},             # files that arrived in the inbox and how they were used
            "ledger": {},            # evidence ledger: one fact per row, with provenance, by fact id
            "read": [],              # papers the Reader has read
            "briefing": None,        # latest briefing
            "history": [],           # earlier briefings (for "what changed")
            "trace": [],             # every agent action
            "calls": []}

def save_state():
    STATE["meta"]["saved"] = now()
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(STATE, f, indent=1, default=str)
    os.replace(tmp, STATE_FILE)

def log(agent, action, detail):
    STATE["trace"].append({"time": now(), "agent": agent, "model": CURRENT["model"], "action": action, "detail": detail})

def banner(agent, text=""):
    print("\n" + "=" * 80 + f"\n  AGENT: {agent}\n" + "=" * 80)
    if text:
        print(textwrap.fill(text, 100))

STAGES = ["scout", "triage", "library", "read", "check", "brief"]

CURRENT = {"agent": "Setup", "model": MODELS[0]}

LIVE_MODELS = list(MODELS)

NO_THINKING_CFG = set()

LLM = "Gemma" if MODEL_MODE == "final" else "Gemini Flash (dev)"

PAUSE_S = 0 if MODEL_MODE == "dev" else 3

BACKOFF = [10, 20, 40]

BUSY = ["429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "503", "UNAVAILABLE", "504", "DEADLINE",
        "imed out", "imeout", "Connection", "RemoteProtocol"]

def call_gemma(contents, tools=None, label="", max_seconds=MAX_SECONDS_PER_CALL):
    """One Gemma request with progress output, backoff on busy errors, then the fallback model.
    Every call is recorded in STATE['calls'] for the report."""
    deadline = time.time() + max_seconds
    t_start, attempts, last_error = time.time(), 0, ""
    order = sorted(LIVE_MODELS, key=lambda m: m != CURRENT["model"])   # last model that worked goes first
    for model in order:
        for attempt in range(len(BACKOFF) + 1):
            if time.time() > deadline:
                break
            attempts += 1
            t0 = time.time()
            print(f"   ...asking {model}" + (f" ({label})" if label else ""), end="", flush=True)
            config = types.GenerateContentConfig(temperature=0, tools=tools)
            if model.startswith("gemini") and model not in NO_THINKING_CFG:
                config.thinking_config = types.ThinkingConfig(thinking_level="LOW")   # faster replies in dev mode
            try:
                resp = client.models.generate_content(model=model, contents=contents, config=config)
                print(f" ok ({time.time() - t0:.0f}s)")
                if model != CURRENT["model"]:
                    print(f"   (switched to {model})")
                    CURRENT["model"] = model
                STATE["calls"].append({"time": now(), "agent": CURRENT["agent"], "label": label, "model": model,
                                       "ok": True, "attempts": attempts, "seconds": round(time.time() - t_start, 1)})
                return resp
            except Exception as e:
                last_error = str(e)
                print(f" failed after {time.time() - t0:.0f}s: {last_error[:120]}")
                if "thinking" in last_error.lower() and model not in NO_THINKING_CFG:
                    NO_THINKING_CFG.add(model)
                    print("   retrying without the thinking setting")
                    continue
                if "404" in last_error or "NOT_FOUND" in last_error or "limit: 0" in last_error:
                    if model in LIVE_MODELS and len(LIVE_MODELS) > 1:
                        LIVE_MODELS.remove(model)
                    print(f"   {model} isn't available on this key, so it is dropped")
                    break
                if not any(k in last_error for k in BUSY):
                    raise                                   # e.g. a bad API key: stop and show it
                wait = BACKOFF[attempt] if attempt < len(BACKOFF) else None
                if wait and time.time() + wait < deadline:
                    print(f"   Google's servers are busy; waiting {wait}s, then retrying {model}")
                    time.sleep(wait)
                else:
                    break                                   # give the other model a turn
    STATE["calls"].append({"time": now(), "agent": CURRENT["agent"], "label": label, "model": "-",
                           "ok": False, "attempts": attempts, "seconds": round(time.time() - t_start, 1),
                           "error": last_error[:200]})
    raise RuntimeError(f"No model answered within {max_seconds}s ({last_error[:80]}).")

def parse_json(text):
    """Pull the first JSON object or list out of a reply (tolerates code fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return json.JSONDecoder().raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    return None

def ask_json(prompt, label="", max_seconds=MAX_SECONDS_PER_CALL):
    """Ask for JSON. Returns None if Gemma is unavailable or the reply isn't JSON, so callers can fall back."""
    try:
        resp = call_gemma(prompt + "\n\nReply with valid JSON only: no commentary, no markdown.",
                          label=label, max_seconds=max_seconds)
    except RuntimeError as e:
        print("   ", e)
        return None
    got = parse_json(resp.text)
    if got is None:
        print("   reply wasn't valid JSON, so the fallback is used")
    return got



def _load():
    for path in (STATE_FILE, SEED_FILE):
        if os.path.exists(path):
            s = json.load(open(path))
            for k, v in new_state().items():
                s.setdefault(k, v)
            s.setdefault("asks", [])
            return s, path
    s = new_state(); s["asks"] = []
    return s, None

STATE, LOADED_FROM = _load()
client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"), http_options=types.HttpOptions(
    timeout=REQUEST_TIMEOUT_S * 1000, retry_options=types.HttpRetryOptions(attempts=1)))
CURRENT = {"agent": "Setup", "model": MODELS[0]}
LIVE_MODELS = list(MODELS)
NO_THINKING_CFG = set()
LLM = "Gemma" if MODEL_MODE == "final" else "Gemini Flash-Lite (dev)"
PAUSE_S = 0 if MODEL_MODE == "dev" else 3


# ---- from notebook 04_tools.py ----
import requests, difflib, html, io

import xml.etree.ElementTree as ET

import pandas as pd

HEADERS = {"User-Agent": "legacy-lit-agent-student-project/4.0"}

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"

YEAR_NOW = datetime.date.today().year

def _get(url, params=None, tries=3, timeout=30):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (400, 404, 422):
                return None            # a real "no", not worth retrying
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None

def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))).strip()

STOP = set("the a an and or of in on to for with by at from as is was were be been are this that these those "
           "it its into than then there their which who whom whose not no but also has have had".split())

def words(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", str(text).lower()) if w not in STOP and len(w) > 1]

def sentences(text):
    return [s for s in re.split(r"(?<=[.!?;])\s+", clean(text)) if s]

def overlap(quote, text):
    """Share of the quote's words found in the best-matching window of 1-3 consecutive sentences of text.
    Robust to small copying differences, but a made-up sentence scores low."""
    q = set(words(quote))
    if not q:
        return 0.0
    sents = [set(words(s)) for s in sentences(text)] or [set(words(text))]
    best = 0.0
    for i in range(len(sents)):
        window = set()
        for j in range(i, min(i + 3, len(sents))):
            window |= sents[j]
            best = max(best, len(q & window) / len(q))
    return round(best, 2)

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()

_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}

def numbers(text):
    """Numbers in a text, including spelled-out ones ("twenty-four" -> 24), so 'Twenty-four children' matches '24 children'."""
    t = str(text or "").lower()
    found = set(re.findall(r"\d+(?:\.\d+)?", t))
    for m in re.finditer(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](one|two|three|four|five|six|seven|eight|nine))?\b", t):
        found.add(str(_TENS[m.group(1)] + (_UNITS.index(m.group(2)) if m.group(2) else 0)))
    for i, w in enumerate(_UNITS):
        if re.search(rf"\b{w}\b", t):
            found.add(str(i))
    return found

def era_of(rec):
    y = str(rec.get("year", ""))
    if not y.isdigit():
        return "unknown"
    return next((label for lo, hi, label in ERAS if lo <= int(y) <= hi), "unknown")

def is_english(rec):
    return (rec.get("language") or "eng").lower() in ("eng", "en", "english", "")

def source_text(rec):
    """What the Reader may read: full text (fetched, delivered or expert-translated) if we have it, else the abstract."""
    return rec.get("text") or rec.get("abstract") or ""

def add_record(rec, found_via):
    old = STATE["records"].get(rec["id"])
    if old:                                   # merge: fill gaps, remember every route that found it
        for k, v in rec.items():
            if v and not old.get(k):
                old[k] = v
        if found_via not in old["found_via"]:
            old["found_via"].append(found_via)
        return old
    rec["found_via"] = [found_via]
    STATE["records"][rec["id"]] = rec
    return rec

def rec_from_epmc(x):
    ji = x.get("journalInfo") or {}
    j = ji.get("journal") or {}
    return {"id": f'{x.get("source")}:{x.get("id")}', "title": clean(x.get("title")),
            "year": str(x.get("pubYear") or ""), "authors": x.get("authorString", ""),
            "journal": clean(j.get("title", "")), "journal_abbrev": j.get("isoabbreviation") or j.get("medlineAbbreviation", ""),
            "issn": j.get("issn") or j.get("essn"), "volume": ji.get("volume"), "issue": ji.get("issue"),
            "pages": x.get("pageInfo"), "pmid": x.get("pmid"),
            "doi": x.get("doi"), "pmcid": x.get("pmcid"), "abstract": clean(x.get("abstractText")),
            "language": (x.get("language") or "eng").lower(), "cited_by": x.get("citedByCount", 0),
            "pub_types": ((x.get("pubTypeList") or {}).get("pubType") or [])}

def search_europepmc(query: str, from_year: int, to_year: int) -> dict:
    """Search Europe PMC (includes PubMed, many older and non-English records) for papers.

    Args:
        query: Search terms, e.g. hymecromone OR "4-methylumbelliferone"
        from_year: Earliest publication year, e.g. 1950
        to_year: Latest publication year, e.g. 2026
    """
    from_year, to_year = int(from_year), int(to_year)
    r = _get(f"{EPMC}/search", {"query": f"({query}) AND PUB_YEAR:[{from_year} TO {to_year}]",
                                "format": "json", "resultType": "core", "pageSize": SEARCH_PAGE_SIZE})
    if not r:
        return {"error": "Europe PMC unavailable, try again"}
    data = r.json()
    found = []
    for x in data.get("resultList", {}).get("result", []):
        rec = add_record(rec_from_epmc(x), f"search: {query} [{from_year}-{to_year}]")
        found.append({"id": rec["id"], "year": rec["year"], "language": rec["language"], "title": rec["title"][:90],
                      "has_abstract": bool(rec["abstract"]), "cited_by": rec.get("cited_by", 0)})
    log(CURRENT["agent"], "search_europepmc", {"query": query, "years": [from_year, to_year],
                                               "total_hits": data.get("hitCount"), "returned": len(found)})
    return {"total_hits": data.get("hitCount"), "results": found}

def get_references(record_id: str) -> dict:
    """Follow a paper's reference list to find older papers it cites (citation chasing). Works best on reviews.

    Args:
        record_id: A paper id from a search result, e.g. MED:35380992
    """
    if ":" not in record_id:
        return {"error": "use an id like MED:35380992"}
    src, ext = record_id.split(":", 1)
    r = _get(f"{EPMC}/{src}/{ext}/references", {"format": "json", "pageSize": 50})
    if not r:
        return {"error": "no reference list available for this paper"}
    found = []
    for x in r.json().get("referenceList", {}).get("reference", []):
        title = clean(x.get("title"))
        if not title:
            continue
        # stable id: the database id if Europe PMC matched it, otherwise a hash of the title (same every session)
        rid = f'{x["source"]}:{x["id"]}' if x.get("id") and x.get("source") else \
              "REF:" + hashlib.sha1(title.lower().encode()).hexdigest()[:10]
        rec = add_record({"id": rid, "title": title, "year": str(x.get("pubYear") or ""),
                          "authors": x.get("authorString", ""), "journal": x.get("journalAbbreviation", ""),
                          "doi": x.get("doi"), "pmcid": None, "abstract": ""}, f"reference list of {record_id}")
        found.append({"id": rec["id"], "year": rec["year"], "title": title[:90]})
    log(CURRENT["agent"], "get_references", {"record": record_id, "references": len(found)})
    return {"references": found[:30], "total": len(found)}

def enrich(rec):
    """Look up the full Europe PMC record (abstract, DOI, PMCID) for a paper found only in a reference list."""
    src, ext = rec["id"].split(":", 1)
    if src in ("MED", "PMC", "AGR", "CBA", "CTX", "ETH", "HIR", "PAT", "PPR"):
        q = f"EXT_ID:{ext} AND SRC:{src}"
    elif rec.get("doi"):
        q = f'DOI:"{rec["doi"]}"'
    else:
        q = f'TITLE:"{rec["title"][:150]}"'
    r = _get(f"{EPMC}/search", {"query": q, "format": "json", "resultType": "core", "pageSize": 1}, tries=1, timeout=15)
    hits = r.json().get("resultList", {}).get("result", []) if r else []
    if not hits:
        return False
    full = rec_from_epmc(hits[0])
    if difflib.SequenceMatcher(None, rec["title"].lower(), full["title"].lower()).ratio() < 0.9:
        return False                       # safeguard: don't merge a different paper's abstract
    for k in ("abstract", "authors", "doi", "pmcid", "journal", "journal_abbrev", "issn", "volume", "issue", "pages", "pmid",
              "language", "pub_types", "cited_by"):
        if full.get(k) and not rec.get(k):
            rec[k] = full[k]
    return bool(rec.get("abstract"))

def find_free_full_text(record_id):
    """Check Europe PMC (open-access full text) and Unpaywall for a free, legal copy. Never uses unofficial sources."""
    rec = STATE["records"][record_id]
    result = {"available": False, "route": None, "url": None, "pdf_url": None}
    if rec.get("pmcid") and _get(f"{EPMC}/{rec['pmcid']}/fullTextXML", tries=1):
        result = {"available": True, "route": "Europe PMC open access",
                  "url": f"https://europepmc.org/article/PMC/{rec['pmcid']}",
                  "pdf_url": f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={rec['pmcid']}&blobtype=pdf"}
    elif rec.get("doi") and "example" not in CONTACT_EMAIL:
        r = _get(f"https://api.unpaywall.org/v2/{rec['doi']}", {"email": CONTACT_EMAIL}, tries=2)
        loc = (r.json().get("best_oa_location") or {}) if r else {}
        if loc.get("url"):
            result = {"available": True, "route": "Unpaywall", "url": loc["url"], "pdf_url": loc.get("url_for_pdf")}
    log("Librarian", "find_free_full_text", {"record": record_id, **result})
    return result

def download_pdf(url, rec):
    """Save a free PDF into the library folder with a readable name. Returns (path, bytes) or (None, None)."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=40)
        data = r.content if r.status_code == 200 and len(r.content) < 30_000_000 else b""
    except requests.RequestException:
        return None, None
    if not data.startswith(b"%PDF"):
        return None, None                            # a landing page, not a PDF
    first_author = re.split(r"[ ,]", rec.get("authors") or "Unknown")[0]
    short = "_".join(words(rec["title"])[:5]) or "paper"
    path = f"{LIBRARY_DIR}/{rec.get('year') or 'nd'}_{first_author}_{short}.pdf"
    open(path, "wb").write(data)
    return path, data

QUESTION_KEYWORDS = {
    "adverse_events": ["adverse", "side effect", "side-effect", "tolerat", "toxic", "safety", "diarrh", "nausea",
                       "hepat", "allerg", "rash", "withdrawn", "discontinu", "well tolerated", "complication"],
    "dosing": ["dose", "dosing", "dosage", "mg", "g/day", "daily", "regimen", "administered", "oral", "intravenous",
               "i.v.", "tablet", "capsule", "three times", "twice", "t.i.d", "per kg"],
    "pharmacokinetics": ["pharmacokinetic", "plasma", "half-life", "bioavailab", "clearance", "glucuronid",
                         "absorption", "excretion", "metabolite", "cmax", "auc"],
    "interactions": ["interaction", "co-administ", "concomitant", "combination", "inhibit", "cyp"],
}

PASSAGE_KEYWORDS = sorted({k for q in QUESTIONS for k in QUESTION_KEYWORDS.get(q, [])} |
                          {"patients", "volunteers", "subjects", "clinical", "trial"})

def fetch_passages(pmcid, names):
    """Download an open-access full text and keep only the paragraphs most about dosing, safety and PK."""
    r = _get(f"{EPMC}/{pmcid}/fullTextXML", tries=2)
    if not r:
        return ""
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return ""
    body = root.find(".//body")
    paras = [clean("".join(p.itertext())) for p in (body if body is not None else root).iter("p")]
    return pick_passages(paras, names)

def pdf_text(data, max_pages=15):
    """Text layer of a PDF; falls back to OCR for scans if ENABLE_OCR is on. Returns (text, method)."""
    text = ""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((page.extract_text() or "") for page in reader.pages[:max_pages])
    except Exception:
        pass
    if len(text.strip()) >= 300:
        return text, "text layer"
    if not ENABLE_OCR:
        return text, "no text layer (scan): turn on ENABLE_OCR"
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        pages = convert_from_bytes(data, dpi=200, first_page=1, last_page=OCR_MAX_PAGES)
        print(f"   running OCR on {len(pages)} page(s)...")
        return "\n\n".join(pytesseract.image_to_string(p) for p in pages), "OCR"
    except Exception as e:
        return text, f"OCR failed: {str(e)[:60]}"

def pdf_chunks(text):
    """Split PDF text into paragraph-sized chunks (PDFs often lack blank lines between paragraphs)."""
    text = re.sub(r"-\n(?=[a-z])", "", text)        # re-join words hyphenated across lines
    chunks = [clean(c) for c in re.split(r"\n\s*\n|(?<=\.)\n(?=[A-Z])", text)]
    if len(chunks) < 5:
        chunks, cur = [], ""
        for s in sentences(text):
            cur += " " + s
            if len(cur) > 700:
                chunks.append(cur.strip()); cur = ""
        chunks.append(cur.strip())
    return [c for c in chunks if c]

def fetch_pdf_passages(url, names):
    """Download a free PDF (e.g. found by Unpaywall) and keep the dosing/safety paragraphs."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=40)
        data = r.content if r.status_code == 200 and len(r.content) < 20_000_000 else b""
    except requests.RequestException:
        return ""
    if not data.startswith(b"%PDF"):
        return ""                                   # a landing page, not a PDF
    text, method = pdf_text(data)
    return pick_passages(pdf_chunks(text), names)

def pick_passages(paras, names, max_chars=None):
    max_chars = max_chars or PASSAGE_CHARS
    scored = []
    for i, p in enumerate(paras):
        low = p.lower()
        score = sum(k in low for k in PASSAGE_KEYWORDS) + 2 * any(n.lower() in low for n in names)
        if score >= 3 and len(p) > 80:
            scored.append((score, i, p))
    if not scored:                                   # nothing obviously on-topic: keep the best-scoring paragraphs anyway
        scored = [(sum(k in p.lower() for k in PASSAGE_KEYWORDS), i, p) for i, p in enumerate(paras) if len(p) > 80]
    keep, total = [], 0
    for score, i, p in sorted(scored, reverse=True):
        if total + len(p) > max_chars:
            continue
        keep.append((i, p)); total += len(p)
    return "\n\n".join(p for i, p in sorted(keep))


# ---- from notebook 05_agent_loop.py ----
def tools_as_declarations(funcs):
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration.from_callable(client=client._api_client, callable=f) for f in funcs])]

def run_agent(name, instructions, tools, max_steps=6):
    """ReAct-style loop with guardrails: tool allow-list, step cap, errors returned to the model, every step logged."""
    print(f"\n--- {name}: up to {max_steps} steps, tools: {[f.__name__ for f in tools]}")
    allowed = {f.__name__: f for f in tools}            # safeguard: only these tools can run
    declarations = tools_as_declarations(tools)
    contents = [types.Content(role="user", parts=[types.Part(text=instructions)])]
    for step in range(1, max_steps + 1):
        try:
            response = call_gemma(contents, tools=declarations, label=f"step {step}")
        except RuntimeError as e:
            print(f"[{name}] stopped early: {e}")
            log(name, "stopped early", str(e))
            return ""
        calls = response.function_calls or []
        if not calls:
            text = (response.text or "").strip()
            short = text[:300] + ("..." if len(text) > 300 else "")
            print(f"\n[{name}] finished. Its closing note (the model's own words, never used as evidence):\n"
                  f"{textwrap.fill(short, 100)}")
            log(name, "finished", text[:500])
            return text
        contents.append(response.candidates[0].content)
        parts = []
        for fc in calls:
            args = dict(fc.args or {})
            print(f"[{name}] step {step}: {fc.name}({json.dumps(args)[:120]})")
            fn = allowed.get(fc.name)
            try:
                result = fn(**args) if fn else {"error": f"tool '{fc.name}' is not allowed"}
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            n = len(result.get("results") or result.get("references") or [])
            print(f"     -> {result.get('error') or f'{n} papers'}")
            parts.append(types.Part(function_response=types.FunctionResponse(name=fc.name, response=result, id=fc.id)))
        contents.append(types.Content(role="user", parts=parts))
        time.sleep(PAUSE_S)   # small pause between steps for the free Gemma tier
    print(f"[{name}] reached the step limit ({max_steps})")
    log(name, "step limit reached", max_steps)
    return ""


# ---- from notebook 09_triage.py ----
REAGENT_WORDS = ["fluoresc", "substrate", "umbelliferyl", "glucosidase", "galactosidase", "glucuronidase", "assay",
                 "sulfatase", "phosphatase activity", "enzyme activity"]

HUMAN_WORDS = ["patients", "patient", "volunteers", "subjects", "man", "women", "men", "clinical", "children"]

def names_drug(rec):
    text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
    return any(n.lower() in text for n in NAMES) or "methylumbelliferone" in text

def prefilter_score(rec):
    """Cheap code score so the model's attention goes to the papers most likely to answer the brief."""
    text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
    score = sum(2 for q in QUESTIONS for k in QUESTION_KEYWORDS.get(q, []) if k in text)
    score += 2 * any(w in text.split() for w in HUMAN_WORDS)
    score -= 3 * sum(w in text for w in REAGENT_WORDS)
    return score + (1 if rec.get("abstract") else 0)

def keyword_triage(rec):
    text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
    rel = [q for q in QUESTIONS if any(k in text for k in QUESTION_KEYWORDS.get(q, []))]
    s = prefilter_score(rec)
    pr = "high" if s >= 8 else "medium" if s >= 4 else "low" if rel else "none"
    return {"relevant_to": rel, "priority": pr, "read_deeper": pr in ("high", "medium"), "reagent_only": False,
            "why": f"keyword fallback (score {s})", "gist_en": None, "by": "keywords"}

def pick_sample(cands):
    """Balanced sample: some non-English papers, a fair share of every era, then the best of the rest."""
    cands = sorted(cands, key=prefilter_score, reverse=True)
    chosen = [r for r in cands if not is_english(r)][:MIN_FOREIGN]
    quota = max(1, TRIAGE_CAP // len(ERAS))
    for _, _, label in ERAS:
        have = sum(era_of(r) == label for r in chosen)
        for r in cands:
            if have >= quota or len(chosen) >= TRIAGE_CAP:
                break
            if r not in chosen and era_of(r) == label:
                chosen.append(r); have += 1
    chosen += [r for r in cands if r not in chosen][:TRIAGE_CAP - len(chosen)]
    return chosen[:TRIAGE_CAP]


# ---- from notebook 11_library.py ----
def citation(rec):
    """Full citation in the form a library request form asks for."""
    vol = f";{rec['volume']}" if rec.get("volume") else ""
    iss = f"({rec['issue']})" if rec.get("issue") else ""
    pages = f":{rec['pages']}" if rec.get("pages") else ""
    ids = "  ".join(x for x in [f"PMID: {rec['pmid']}" if rec.get("pmid") else "", f"DOI: {rec['doi']}" if rec.get("doi") else "",
                                f"ISSN: {rec['issn']}" if rec.get("issn") else ""] if x)
    return (f"{rec.get('authors') or 'Unknown authors'} {rec['title']} "
            f"{rec.get('journal_abbrev') or rec.get('journal') or ''}. {rec.get('year', '')}{vol}{iss}{pages}. {ids}").strip()

def to_read_list():
    order = {"high": 0, "medium": 1, "low": 2}
    ids = [i for i, t in STATE["triage"].items() if t.get("read_deeper")]
    return sorted(ids, key=lambda i: (order.get(STATE["triage"][i]["priority"], 3), STATE["records"][i].get("year") or ""))


# ---- from notebook 14_read.py ----
STUDY_TYPES = ["randomised controlled trial", "controlled clinical trial", "uncontrolled clinical study",
               "pharmacokinetic study", "case report or series", "review", "animal study", "in vitro study", "other"]

def to_num(x):
    try:
        return float(str(x).replace(",", "")) if x not in (None, "", "null") else None
    except ValueError:
        return None

def may_read(rec):
    """The translation rule, enforced in code: machine-translated or untranslated text is never read as evidence."""
    return is_english(rec) or bool(rec.get("expert_translated"))

def reading_level(rec):
    if rec.get("expert_translated"):
        return "expert translation"
    if rec.get("text"):
        return "full text"
    return "abstract only" if rec.get("abstract") else "title only"


# ---- from notebook 15_check.py ----
ISSUES = {  # what the Sceptic agent may raise (anything else is ignored); severity decides the fact's status
    "duplicate_of": "major", "conflicts_with": "major", "animal_not_human": "major", "per_kg_vs_total": "major",
    "not_about_drug": "major", "overstated": "major", "single_small_study": "minor", "dose_unclear": "minor"}

def dose_arithmetic_ok(f):
    """Each mg/day value must follow from the written dose: a number in it (in mg, or g x 1000), times 1-4 doses a day."""
    targets = [v for v in (f.get("dose_mg_per_day"), f.get("dose_mg_per_day_max")) if v is not None]
    if not targets:
        return None
    nums = [float(x) for x in numbers(f.get("dose"))]
    ok = lambda t: any(abs(t - x * u * k) < 0.5 for x in nums for u in (1, 1000) for k in (1, 2, 3, 4))
    return all(ok(t) for t in targets)

FAKE_QUOTE = "Three patients receiving hymecromone 1200 mg daily died of acute hepatic failure within six weeks."


# ---- from notebook 17_brief.py ----
import html as _html

def _e(s):
    return _html.escape(str(s if s is not None else ""))

def fact_text(f):
    return " ".join(str(f.get(k) or "") for k in ("fact", "quote", "dose", "population"))

def mgday(f):
    lo, hi = f.get("dose_mg_per_day"), f.get("dose_mg_per_day_max") or f.get("dose_mg_per_day")
    return f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"

def major(f):
    return [txt for who, txt, sev in f["issues"] if sev == "major"]

TD = 'style="padding:5px 8px;border-top:1px solid #e3e3e3;vertical-align:top;text-align:left"'

TH = 'style="padding:5px 8px;text-align:left;font-size:11px;color:#555;border-bottom:1px solid #ccc"'

def render_briefing():
    """The briefing as (html, text). Used by the notebook and by the Hugging Face app."""
    if not STATE.get("briefing"):
        return "<i>No briefing yet.</i>", ""
    B = STATE["briefing"]
    prev = STATE["history"][-1] if STATE["history"] else None
    cite = {}                                                      # paper id -> citation number, in order of first use
    def cnum(rid):
        return cite.setdefault(rid, len(cite) + 1)

    def table(headers, rows):
        return ('<table style="border-collapse:collapse;width:100%;font-size:12px;color:#1f2328;margin:6px 0 4px">'
                + "<tr>" + "".join(f"<th {TH}>{h}</th>" for h in headers) + "</tr>"
                + "".join("<tr>" + "".join(f"<td {TD}>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")

    conf_colour = {"high": ("#ffffff", "#2e7d32"), "moderate": ("#7a4b00", "#ffe8b3"), "low": ("#ffffff", "#c62828")}
    sections, text_lines = [], [f"BRIEFING on {DRUG} ({B['time']}, {B['model']})"]
    for q, a in B["answers"].items():
        L = STATE["ledger"]
        fg, bg = conf_colour[a["confidence"]]
        pts, qlines = "", []
        for p in a["points"]:
            f = L.get(p["fact"])
            if not f:
                continue
            tag = (' <span style="color:#c62828;font-size:11px">(challenged: ' + _e("; ".join(major(f))) + ")</span>"
                   if f["status"] == "challenged" else "")
            new = (' <span style="color:#1565c0;font-size:11px;font-weight:600">NEW</span>'
                   if prev and p["fact"] not in prev["answers"].get(q, {}).get("fact_ids", []) else "")
            pts += f'<li style="margin:3px 0">{_e(p["text"])} <b>[{cnum(f["paper"])}]</b>{tag}{new}</li>'
            qlines.append(f"  - {p['text']} [{cite[f['paper']]}]" + (" (challenged)" if f["status"] == "challenged" else ""))
        old_ids = set(prev["answers"].get(q, {}).get("fact_ids", [])) if prev else None
        facts = [dict(f, _new=(old_ids is not None and fid not in old_ids)) for fid, f in L.items()
                 if f["question"] == q and f["status"] in ("verified", "challenged")]
        NEWTAG = ' <span style="color:#1565c0;font-size:10px;font-weight:600">NEW</span>'
        st = lambda f: ("verified" if f["status"] == "verified" else '<span style="color:#c62828">challenged</span>') + (NEWTAG if f["_new"] else "")
        extra = ""
        if q == "dosing":
            rows = [[f"[{cnum(f['paper'])}]" + ("*" if f.get("secondary") else ""), _e(STATE["records"][f["paper"]]["year"]), _e(f["study_type"]),
                     _e(f"{f.get('population') or ''}" + (f" (n={f['n']})" if f.get("n") else "")), _e(f.get("route") or "-"),
                     _e(f.get("dose") or "-"), (mgday(f) if f.get("mgday_ok") and f["status"] == "verified" else "-"),
                     st(f)]
                    for f in facts if f.get("species") == "human" and f.get("dose")]
            if rows:
                extra += table(["Ref", "Year", "Design", "Population", "Route", "Dose as written", "mg/day", "Status"], rows)
            rng = {}
            for f in facts:
                if f["status"] == "verified" and f.get("species") == "human" and f.get("mgday_ok"):
                    rng.setdefault(f.get("route") or "route not stated", []).extend(
                        [v for v in (f["dose_mg_per_day"], f.get("dose_mg_per_day_max")) if v is not None])
            if rng:
                extra += "<div style='font-size:12px'><b>Human daily dose range (verified only):</b> " + "; ".join(
                    f"{_e(r)} {min(v):g}–{max(v):g} mg/day" for r, v in rng.items()) + " <span style='color:#777'>(second-hand reports marked * in the table)</span></div>"
        if q == "adverse_events":
            rows = [[f"[{cnum(f['paper'])}]" + ("*" if f.get("secondary") else ""), _e(STATE["records"][f["paper"]]["year"]), _e(f["species"]), _e(f["study_type"]),
                     _e(f["fact"]), st(f)]
                    for f in facts]
            if rows:
                extra += table(["Ref", "Year", "Species", "Design", "Reported", "Status"], rows)
        # What's missing for this question
        tq = [t for t in STATE["translation_queue"] if t["status"].startswith("QUEUED") and (q in t["questions"] or not t["questions"])]
        req = [o for o in STATE["outbox"] if o["status"].startswith("APPROVED") and q in STATE["triage"].get(o["record"], {}).get("relevant_to", [])]
        unread = [i for i, t in STATE["triage"].items() if q in t.get("relevant_to", []) and t.get("priority") == "high"
                  and i not in STATE["read"] and may_read(STATE["records"][i])]
        gaps = []
        if tq:
            gaps.append(f"{len(tq)} relevant non-English paper(s) awaiting expert translation (" +
                        ", ".join(f"{STATE['records'][t['record']]['year']} {t['language']}" for t in tq[:4]) + ")")
        if req:
            gaps.append(f"{len(req)} library request(s) still to arrive")
        if unread:
            gaps.append(f"{len(unread)} high-priority paper(s) not read yet (raise READ_CAP)")
        changed = ""
        if prev:
            old = set(prev["answers"].get(q, {}).get("fact_ids", []))
            added, gone = set(a["fact_ids"]) - old, old - set(a["fact_ids"])
            changed = (f"<div style='font-size:11px;color:#1565c0;margin-top:4px'>Since {prev['time']}: {len(added)} new fact(s), "
                       f"{len(gone)} removed{', answer updated' if prev['answers'].get(q, {}).get('answer') != a['answer'] else ''}.</div>")
        sections.append(
            f'<div style="margin:14px 0 6px;font-size:14px;font-weight:700">{_e(QUESTIONS[q])} '
            f'<span style="display:inline-block;margin-left:6px;padding:1px 8px;border-radius:9px;font-size:11px;color:{fg};'
            f'background:{bg}">{a["confidence"]} confidence</span></div>'
            f'<div>{_e(a["answer"])}</div><ul style="margin:6px 0 4px 18px;padding:0">{pts}</ul>{extra}'
            + (f'<div style="font-size:12px;color:#555"><i>{_e(a["caveat"])}</i></div>' if a["caveat"] else "")
            + (f'<div style="font-size:12px;color:#8a5a00;margin-top:4px"><b>Still missing:</b> {_e("; ".join(gaps))}</div>' if gaps else "")
            + changed)
        text_lines += [f"\n{QUESTIONS[q]} [{a['confidence']} confidence]", f"  {a['answer']}"] + qlines
        if gaps:
            text_lines.append("  Still missing: " + "; ".join(gaps))

    refs = "".join(f'<div style="font-size:11px;margin:2px 0">[{n}] {_e(citation(STATE["records"][rid]))} '
                   f'<span style="color:#777">({reading_level(STATE["records"][rid])})</span></div>' for rid, n in cite.items())
    text_lines.append("\nREFERENCES")
    text_lines += [f"[{n}] {citation(STATE['records'][rid])} ({reading_level(STATE['records'][rid])})" for rid, n in cite.items()]
    BRIEFING_HTML = (
        f'<div style="background:#ffffff;color:#1f2328;padding:16px 18px;border-radius:8px;font-family:Helvetica,Arial,sans-serif;'
        f'font-size:13px;max-width:1100px;line-height:1.4">'
        f'<div style="font-size:17px;font-weight:700">Evidence briefing: {_e(DRUG)}</div>'
        f'<div style="color:#666;font-size:12px">{_e(B["time"])} · answered by {_e(B["model"])} from the evidence ledger only · '
        f'{sum(f["status"] == "verified" for f in STATE["ledger"].values())} verified, '
        f'{sum(f["status"] == "challenged" for f in STATE["ledger"].values())} challenged, '
        f'{sum(f["status"] == "rejected" for f in STATE["ledger"].values())} rejected facts</div>'
        + "".join(sections)
        + f'<div style="margin-top:14px;font-weight:700;font-size:12px">References</div>{refs}</div>')
    BRIEFING_TEXT = "\n".join(text_lines)
    return BRIEFING_HTML, BRIEFING_TEXT


# ---- from notebook 18b_ask.py ----
import html as _html

def _words(t):
    return set(words(t))

def _rank(items, query_words, k):
    scored = [(len(query_words & _words(text)), key, text) for key, text in items]
    return [(key, text) for s, key, text in sorted(scored, reverse=True)[:k] if s > 0]

def gather_context(question, keywords, k_facts=10, k_papers=10):
    """Labelled evidence the model may use: ledger facts (F1..) and papers in the pool (R1..), most relevant first."""
    qw = _words(question + " " + " ".join(keywords))
    facts = _rank([(fid, f"{f['fact']} {f.get('dose') or ''} {f.get('population') or ''} "
                         f"{STATE['records'][f['paper']]['year']} {STATE['records'][f['paper']]['title']}")
                   for fid, f in STATE["ledger"].items() if f["status"] in ("verified", "challenged", "unchecked")], qw, k_facts)
    papers = _rank([(rid, f"{r['year']} {r['title']} {r.get('authors', '')[:80]} {(r.get('abstract') or '')[:400]}")
                    for rid, r in STATE["records"].items() if may_read(r)], qw, k_papers)
    labels = {f"F{i}": ("fact", fid, text) for i, (fid, text) in enumerate(facts, 1)}
    labels.update({f"R{i}": ("paper", rid, text) for i, (rid, text) in enumerate(papers, 1)})
    return labels

def try_answer(question, labels):
    """One request: answer from the labelled items only. Code then checks citations and numbers."""
    if not labels:
        return None
    listing = "\n".join(f"{lab}: {text[:450]}" + (f" [status: {STATE['ledger'][key]['status']}]" if kind == "fact" else "")
                        for lab, (kind, key, text) in labels.items())
    got = ask_json(f"""Answer the reviewer's question using ONLY the items below (F = checked facts with quotes,
R = papers: year, title, authors, abstract). If they don't answer it, say so.
QUESTION: {question}
ITEMS:
{listing}
Return JSON: {{"answerable": true/false, "answer": "max 80 words", "cites": ["F1", "R3"], "missing": "what would be needed, one sentence"}}""",
                   label="investigator: answer")
    if not isinstance(got, dict):
        return None
    cites = [c for c in got.get("cites") or [] if c in labels]            # invented labels dropped
    support = " ".join(labels[c][2] for c in cites)
    ans = str(got.get("answer") or "")
    checks = {"has_citations": bool(cites), "numbers_in_sources": numbers(ans) <= numbers(support) if cites else False}
    ok = bool(got.get("answerable")) and all(checks.values())
    return {"answer": ans, "cites": cites, "missing": str(got.get("missing") or ""), "ok": ok, "checks": checks}

def investigate(question, keywords, max_new_papers):
    """Go and find more: the agent searches, code triages and fetches, the Reader reads, code checks."""
    log_lines, before = [], set(STATE["records"])
    CURRENT["agent"] = "Investigator"
    run_agent("Investigator", f"""You are investigating this question about {DRUG}: {question}
Known names: {", ".join(NAMES)}. Useful terms: {", ".join(keywords)}.
Run up to 3 targeted search_europepmc searches (choose sensible year ranges) and, if useful, get_references on one
relevant paper. Never invent ids. Finish with one sentence.""", [search_europepmc, get_references], max_steps=3)
    new = [STATE["records"][i] for i in STATE["records"] if i not in before and names_drug(STATE["records"][i])]
    log_lines.append(f"searched Europe PMC: {len(new)} new paper(s) that name the drug")
    if not new:
        return log_lines, []
    # Quick triage of the new papers against THIS question (one request, short labels)
    batch = sorted(new, key=prefilter_score, reverse=True)[:10]
    listing = "\n".join(f"P{k} | {r['year']} | {LANGUAGES.get(r.get('language', 'eng'), r.get('language'))} | {r['title'][:150]} | "
                        f"{(r.get('abstract') or '(no abstract)')[:300]}" for k, r in enumerate(batch, 1))
    got = ask_json(f"""Which of these papers could help answer: {question}
{listing}
Return a JSON list: [{{"p": "P1", "useful": true, "why": "max 12 words"}}]""", label="investigator: triage")
    useful = [batch[int(str(a["p"]).upper().lstrip("P")) - 1] for a in (got if isinstance(got, list) else [])
              if isinstance(a, dict) and a.get("useful") and str(a.get("p", "")).upper().lstrip("P").isdigit()
              and 0 < int(str(a["p"]).upper().lstrip("P")) <= len(batch)]
    if got is None:
        useful = batch[:max_new_papers]                    # model unavailable: take the best-scoring papers
    log_lines.append(f"triaged {len(batch)}: {len(useful)} look useful")
    read, qkey = [], "ask: " + question[:60]
    for rec in useful[:max_new_papers]:
        rid = rec["id"]
        STATE["triage"].setdefault(rid, {"priority": "high", "relevant_to": [], "read_deeper": True, "why": f"for: {question[:60]}",
                                         "by": "Investigator", "sampled": False})
        res = find_free_full_text(rid)
        if res["available"] and rec.get("pmcid") and not rec.get("text"):
            rec["text"] = fetch_passages(rec["pmcid"], NAMES)
        elif res["available"] and res.get("pdf_url") and not rec.get("text"):
            path, data = download_pdf(res["pdf_url"], rec)
            if path:
                rec["text"] = pick_passages(pdf_chunks(pdf_text(data)[0]), NAMES)
        if not may_read(rec):                              # the translation rule still applies
            if not any(q["record"] == rid for q in STATE["translation_queue"]):
                STATE["translation_queue"].append({"record": rid, "language": LANGUAGES.get(rec.get("language"), rec.get("language")),
                                                   "citation": citation(rec), "gist (machine, triage only)": None,
                                                   "why": f"for: {question[:80]}", "questions": qkey,
                                                   "copy": "needs a library copy", "status": "QUEUED FOR EXPERT TRANSLATION"})
            log_lines.append(f"{rec['year']} {LANGUAGES.get(rec.get('language'), '')} paper queued for expert translation")
            continue
        if not source_text(rec):
            continue
        if not res["available"] and not any(q["record"] == rid for q in STATE["outbox"]):
            STATE["outbox"].append({"record": rid, "citation": citation(rec), "reason": f"for: {question[:80]}",
                                    "priority": "high", "status": "AWAITING YOUR APPROVAL"})
        facts = ask_json(f"""Read this paper and record ONLY facts that help answer: {question}
Use only the text below. Return [] if nothing relevant.
PAPER: {rec['title']} ({rec['year']})
{source_text(rec)[:PASSAGE_CHARS]}
Return a JSON list (max 4): [{{"fact": "one sentence", "species": "human|animal|in vitro", "study_type": one of {STUDY_TYPES},
"population": "...", "n": integer or null, "route": "... or null", "dose_text": "as written or null",
"dose_mg_per_day_min": number or null, "dose_mg_per_day_max": number or null,
"quote": "one sentence copied word for word from the paper"}}]""", label=f"investigator: read {rec['year']}", max_seconds=240)
        k = 0
        for f in facts if isinstance(facts, list) else []:
            if not isinstance(f, dict) or not f.get("fact"):
                continue
            quote_ok = overlap(f.get("quote") or "", source_text(rec)) >= OVERLAP_THRESHOLD   # same check as the Sceptic
            if not quote_ok:
                continue
            k += 1
            n_sub = to_num(f.get("n"))
            st = str(f.get("study_type") or "other").lower()
            fact = {"paper": rid, "question": qkey, "fact": str(f["fact"])[:300], "study_type": st if st in STUDY_TYPES else "other",
                    "species": str(f.get("species") or "").lower() or None, "population": f.get("population"),
                    "n": int(n_sub) if n_sub and n_sub == int(n_sub) else None, "route": f.get("route"), "dose": f.get("dose_text"),
                    "dose_mg_per_day": to_num(f.get("dose_mg_per_day_min")),
                    "dose_mg_per_day_max": to_num(f.get("dose_mg_per_day_max")) or to_num(f.get("dose_mg_per_day_min")),
                    "quote": f.get("quote"), "read_from": reading_level(rec), "read_by": CURRENT["model"],
                    "status": "verified", "issues": [], "overlap": overlap(f.get("quote") or "", source_text(rec)), "added": now()}
            if numbers(fact["dose"]) and not numbers(fact["dose"]) <= numbers(source_text(rec)):
                fact["status"] = "challenged"; fact["issues"].append(("code", "dose numbers not found in the paper", "major"))
            fact["mgday_ok"] = dose_arithmetic_ok(fact)
            if fact["mgday_ok"] is False:
                fact["status"] = "challenged"; fact["issues"].append(("code", "dose arithmetic does not add up", "major"))
            STATE["ledger"][f"{rid}#ask{len(STATE['asks'])}-{k}"] = fact
        if rid not in STATE["read"]:
            STATE["read"].append(rid)
        read.append(rid)
        log_lines.append(f"read {rec['year']} '{rec['title'][:60]}' ({reading_level(rec)}): {k} checked fact(s) added")
        save_state()
        time.sleep(PAUSE_S)
    return log_lines, read

def ask(question, max_new_papers=3, search=True, show=True):
    """Ask anything. Answers from the ledger and pool first; investigates (searches, reads) only if needed."""
    banner("Investigator", question)
    CURRENT["agent"] = "Investigator"
    plan = ask_json(f"""A reviewer asks about {DRUG}: "{question}"
Give search help. Return JSON: {{"keywords": [up to 6 words or short phrases, include synonyms], "needs_human_data": true/false}}""",
                    label="investigator: plan")
    keywords = [str(k) for k in (plan or {}).get("keywords", [])][:6] if isinstance(plan, dict) else []
    steps = [f"keywords: {', '.join(keywords) or '(none)'}"]
    labels = gather_context(question, keywords)
    result = try_answer(question, labels)
    steps.append(f"checked what we already have: {sum(v[0] == 'fact' for v in labels.values())} facts, "
                 f"{sum(v[0] == 'paper' for v in labels.values())} papers -> "
                 + ("answered" if result and result["ok"] else "not enough"))
    added = []
    if not (result and result["ok"]) and search:
        more, added = investigate(question, keywords, max_new_papers)
        steps += more
        labels = gather_context(question, keywords)
        result = try_answer(question, labels)
        steps.append("answered with the new evidence" if result and result["ok"] else "still not enough to answer")
    entry = {"time": now(), "question": question, "model": CURRENT["model"], "steps": steps, "added_papers": added,
             "answer": (result or {}).get("answer") if result and result["ok"] else None,
             "missing": (result or {}).get("missing", ""),
             "cites": [(labels[c][0], labels[c][1]) for c in (result or {}).get("cites", [])] if result and result["ok"] else []}
    STATE["asks"].append(entry)
    log("Investigator", "ask", {"question": question, "answered": bool(entry["answer"]), "papers_added": len(added)})
    save_state()
    if show:
        show_answer(entry)
    return entry

def answer_html(entry):
    """The answer card as HTML (used in the notebook and in the Gradio app)."""
    e = lambda s: _html.escape(str(s if s is not None else ""))
    refs, seen = [], {}
    for kind, key in entry["cites"]:
        rid = STATE["ledger"][key]["paper"] if kind == "fact" else key
        if rid not in seen:
            seen[rid] = len(seen) + 1
            r = STATE["records"][rid]
            quote = f'<div style="color:#555;font-style:italic;margin-left:14px">“{e(STATE["ledger"][key]["quote"])}”</div>' if kind == "fact" else ""
            refs.append(f'<div style="font-size:12px;margin:4px 0">[{seen[rid]}] {e(citation(r))} '
                        f'<span style="color:#777">({reading_level(r)})</span>{quote}</div>')
    body = (f'<div style="font-size:14px">{e(entry["answer"])} <b>{" ".join(f"[{n}]" for n in seen.values())}</b></div>'
            if entry["answer"] else
            f'<div style="font-size:14px;color:#8a5a00"><b>Not answered yet.</b> {e(entry["missing"] or "The evidence found so far does not answer this; try a more specific question or raise max_new_papers.")}</div>')
    tq = [t for t in STATE["translation_queue"] if t.get("questions", "").startswith("ask: " + entry["question"][:60])]
    pend = [o for o in STATE["outbox"] if o["status"] == "AWAITING YOUR APPROVAL" and o["reason"].startswith("for: " + entry["question"][:60])]
    extra = ""
    if tq:
        extra += f'<div style="font-size:12px;color:#8a5a00;margin-top:6px">{len(tq)} non-English paper(s) queued for expert translation.</div>'
    if pend:
        extra += (f'<div style="font-size:12px;color:#8a5a00">{len(pend)} library request(s) drafted: re-run the Librarian cell '
                  f'to approve them.</div>')
    return (
        f'<div style="background:#fff;color:#1f2328;padding:14px 16px;border-radius:8px;font-family:Helvetica,Arial,sans-serif;'
        f'font-size:13px;max-width:1000px;line-height:1.4"><div style="color:#666;font-size:12px">Question</div>'
        f'<div style="font-size:15px;font-weight:700;margin-bottom:8px">{e(entry["question"])}</div>{body}{extra}'
        + (f'<div style="margin-top:10px;font-weight:700;font-size:12px">Sources</div>{"".join(refs)}' if refs else "")
        + f'<div style="margin-top:10px;font-size:11px;color:#777">What the Investigator did: {e(" · ".join(entry["steps"]))} '
          f'· answered by {e(entry["model"])}; every number in the answer was checked against the cited sources.</div></div>')
