"""Drug evidence agent (v4.2): the agents and checks from the Colab notebook (drug_evidence_agent_v4_2.ipynb), packaged
for the Streamlit app. Works for any drug: the drug, the brief's questions and the model mode are inputs, not settings.

Nothing runs at import. The app (or a script) calls, in order:
  set_mode("dev" | "final")            which model family answers (one codebase, the model is the only switch)
  check_scope(drug, questions)         scope guard: is it a drug or compound, are the questions about its evidence?
  suggest_names()                      PubChem synonyms, filtered by code, checked in Europe PMC, picked by the model
  start_run(names, sources)            the reviewer's confirmed names; loads or creates the saved run for this drug
  ask(question)                        the Investigator (refuses off-topic questions unless force=True)
activate(config) replays all of that from a saved config without network calls (the app does this on every rerun).
"""
import os, time, json, re, textwrap, datetime, hashlib, html, io, difflib, threading, urllib.parse
import xml.etree.ElementTree as ET
import requests
from google import genai
from google.genai import types

# =====================================================================================================================
# Settings (notebook cell 2). Everything that depends on the drug or the mode is set by the functions further down.
# =====================================================================================================================
# THE BRIEF: question templates. {DRUG} is filled in with the drug. Keys that match QUESTION_KEYWORDS in the tools
# section (adverse_events, dosing, pharmacokinetics, interactions) get keyword support; other keys get their keywords
# and search terms from the model during the scope check (fallback: the question's own words).
QUESTION_TEMPLATES = {
    "adverse_events": "What adverse events or side effects have been reported in people given {DRUG}?",
    "dosing":         "What doses, routes and regimens of {DRUG} have been given to people?",
}

# DRUG NAMES: profile names + MANUAL_NAMES + PubChem synonyms (code-filtered, checked in Europe PMC, optionally picked
# by the model). The reviewer confirms or edits the list before anything is searched. It is saved with the run.
MANUAL_NAMES = []             # names you always want searched, e.g. ["Glucophage"]
AUTO_SYNONYMS = True          # False = only the profile names + MANUAL_NAMES
SYNONYM_MODEL_PASS = True     # True = the model picks the useful names from the candidates (it can't add new ones)
MAX_NAMES = 12                # most names the Scout searches with

# SCOPE GUARD: keeps the system on drugs and their evidence ("french fries" is refused). The drug must resolve in
# PubChem or ChEMBL, or the model must judge it a real drug or compound (obscure and investigational compounds pass),
# and each question must be about that compound's evidence. ask() questions are checked the same way.
# The reviewer can override a refusal (the app shows an override button; in code: ask(q, force=True)).
SCOPE_GUARD = True
ALLOW_OUT_OF_SCOPE = False

# OPTIONAL DRUG-SPECIFIC EXTRAS (hymecromone is the worked example). A drug with no profile gets the general defaults:
# no extra exclusion words, and a general Triage instruction to drop lab-reagent or different-substance papers.
DRUG_PROFILES = {
    "hymecromone": {
        "names": ["hymecromone", "4-methylumbelliferone", "7-hydroxy-4-methylcoumarin", "beta-methylumbelliferone",
                  "imecromone", "hymécromone", "Cantabiline", "Himecol"],
        "match_terms": ["methylumbelliferone"],
        "enrich_terms": ["methylumbelliferone", "umbelliferone"],
        "exclude_words": ["fluoresc", "substrate", "umbelliferyl", "glucosidase", "galactosidase", "glucuronidase",
                          "assay", "sulfatase", "phosphatase activity", "enzyme activity"],
        "exclude_note": "4-methylumbelliferone is also a common laboratory fluorescent reagent; such papers are irrelevant.",
        "exclude_label": "Lab-reagent uses of 4-MU flagged and removed",
        "scout_hint": "Older work was often published in Italian and French.",
        "examples": ["What is the name of the 2026 paper where the dose goes up to 3600 mg per day?",
                     "Has hymecromone been given to children, and at what dose?",
                     "Were liver problems reported in any of the older Italian or French studies?"],
    },
}

LANGUAGES = {"eng": "English", "ita": "Italian", "fre": "French", "ger": "German", "spa": "Spanish"}
ERAS = [(1900, 1969, "1950s-60s"), (1970, 1994, "1970-94"), (1995, 2019, "1995-2019"), (2020, 2100, "2020+ (COVID era)")]

# MODEL SWITCH: chosen in the app before anything else runs.
# "dev"   = fast Gemini Flash models on the same API key, for building and testing
# "final" = Gemma 4, for the run you submit (the report checks that no other model answered)
MODEL_SETS = {"final": ["gemma-4-31b-it", "gemma-4-26b-a4b-it"],     # gemma-3 models return 404 on the free key
              "dev":   ["gemini-3.5-flash-lite", "gemini-3.8-flash"]}  # Flash-Lite first: far higher free daily limit
MODE_LABELS = {"dev": "Development (Gemini Flash-Lite)", "final": "Final (Gemma 4)"}

CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "student@ucdconnect.ie")   # Unpaywall needs a real-looking email

# Run control (the app never prompts: library requests are drafted and wait for approval in the notebook)
AUTO_APPROVE = False
RERUN = set()

# Size of the run
TRIAGE_CAP = 40
TRIAGE_BATCH = 10
MIN_FOREIGN = 8
READ_CAP = 8
SEARCH_PAGE_SIZE = 25
ENRICH_MAX = 20
ENRICH_BUDGET_S = 90
PASSAGE_CHARS = 3500          # max characters of each paper the Reader sees
ENABLE_OCR = False
OCR_MAX_PAGES = 8
OVERLAP_THRESHOLD = 0.70      # a quote must share 70% of its words with 1-3 consecutive sentences of its paper
REQUEST_TIMEOUT_S = 90
MAX_SECONDS_PER_CALL = 180

# Storage: persistent /data if the host has it, otherwise a local folder (reset when the app restarts).
OUT_DIR = "/data/run" if os.path.isdir("/data") and os.access("/data", os.W_OK) else "run"
os.makedirs(OUT_DIR, exist_ok=True)

# One lock for everything that switches or changes the module's globals (the app may serve several browser tabs).
LOCK = threading.RLock()

# ---- Mode- and drug-dependent globals (placeholders until set_mode / set_drug / start_run) ----
MODEL_MODE, MODELS, LLM, PAUSE_S = None, [], "", 0
CURRENT = {"agent": "Setup", "model": "-"}
LIVE_MODELS = []
NO_THINKING_CFG = set()
client = None
DRUG, QUESTIONS, PROFILE, RUN_NAME = "", {}, {}, None
MATCH_TERMS, ENRICH_TERMS, EXCLUDE_WORDS, REAGENT_WORDS = [], [], [], []
EXCLUDE_NOTE = EXCLUDE_LABEL = SCOUT_HINT = ""
EXAMPLE_QUESTIONS = []
NAMES, DRUG_TERMS, ENRICH_TITLE_TERMS = [], [], []
SCOPE, NAME_SOURCES, NAME_INFO, PUBCHEM_RAW = None, {}, {}, []
EXTRA_SCOUT_TERMS, PASSAGE_KEYWORDS = {}, []
RUN_DIR = STATE_FILE = LIBRARY_DIR = INBOX_DIR = None
SEED_FILE = "state.json"      # optional: a Colab run's state.json committed next to the app (used if it is the same drug)
STATE, LOADED_FROM = {}, None
_RUNS = {}                    # (run name, mode) -> (state, loaded from): runs already open in this process
_ACTIVE = None                # the config activate() last applied


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def run_name_for(drug):
    """Notebook cell 2: the run name comes from the drug (hymecromone -> "hymecromone_v4", as in v4.1)."""
    return (re.sub(r"[^a-z0-9]+", "_", str(drug).strip().lower()).strip("_") or "drug") + "_v4"


def set_mode(mode):
    """The model switch. Creates the model client (the key comes from the GOOGLE_API_KEY environment variable)."""
    global MODEL_MODE, MODELS, LIVE_MODELS, LLM, PAUSE_S, client
    if mode not in MODEL_SETS:
        raise ValueError(f"mode must be one of {list(MODEL_SETS)}")
    if mode == MODEL_MODE:
        return
    MODEL_MODE, MODELS = mode, list(MODEL_SETS[mode])
    LIVE_MODELS = list(MODELS)
    CURRENT["model"] = MODELS[0]
    LLM = "Gemma" if mode == "final" else "Gemini Flash-Lite (dev)"
    PAUSE_S = 0 if mode == "dev" else 3
    key = os.environ.get("GOOGLE_API_KEY")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(       # no key: no client (the app says so)
        timeout=REQUEST_TIMEOUT_S * 1000, retry_options=types.HttpRetryOptions(attempts=1))) if key else None


def set_drug(drug, templates=None):
    """Notebook cell 2's drug-derived settings: questions, profile extras, examples and run name."""
    global DRUG, QUESTIONS, PROFILE, RUN_NAME, MATCH_TERMS, ENRICH_TERMS, EXCLUDE_WORDS, REAGENT_WORDS
    global EXCLUDE_NOTE, EXCLUDE_LABEL, SCOUT_HINT, EXAMPLE_QUESTIONS
    DRUG = re.sub(r"\s+", " ", str(drug)).strip()
    if not DRUG:
        raise ValueError("Type a drug name first.")
    QUESTIONS = {k: str(v).replace("{DRUG}", DRUG) for k, v in (templates or QUESTION_TEMPLATES).items()}
    PROFILE = DRUG_PROFILES.get(DRUG.lower(), {})
    MATCH_TERMS = PROFILE.get("match_terms", [])
    ENRICH_TERMS = PROFILE.get("enrich_terms", [])
    EXCLUDE_WORDS = PROFILE.get("exclude_words", [])
    REAGENT_WORDS = EXCLUDE_WORDS          # v4.2: drug-specific (empty for a drug with no profile)
    EXCLUDE_NOTE = PROFILE.get("exclude_note",
        f"Papers where {DRUG} (or one of its names) is used only as a laboratory reagent, research tool or assay substrate, "
        f"or where a name refers to a different substance, are irrelevant: mark them reagent_only.")
    EXCLUDE_LABEL = PROFILE.get("exclude_label", "Off-target uses (lab reagent, research tool, different substance) flagged and removed")
    SCOUT_HINT = PROFILE.get("scout_hint", "Older work may not be in English: try names in other languages and trade names.")
    EXAMPLE_QUESTIONS = PROFILE.get("examples", [
        f"Has {DRUG} been given to children, and at what dose?",
        f"Were liver problems reported in people taking {DRUG}?",
        f"Were any adverse events reported in the older non-English studies of {DRUG}?"])
    RUN_NAME = run_name_for(DRUG)


# ---- core: saved state, audit trail, and one robust model client (notebook cell 3) ----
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




# ---- tools (notebook cell 4) ----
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



# ---- scope check, drug names and question keywords (notebook cell 4b, v4.2) ----
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_CODE_PREFIXES = ("unii", "chembl", "chebi", "dtxsid", "dtxcid", "nsc", "akos", "mfcd", "zinc", "schembl", "bdbm",
                  "einecs", "ec ", "cas", "smr", "mls", "brd", "kbio", "spectrum", "prestwick", "bspbio", "ccg", "ncgc",
                  "tox21", "nci", "inchi", "wln", "brn", "lopac", "opera", "hms", "pubchem", "dsstox", "ksc", "ls-",
                  "hy-", "cs-", "sbi-", "db0", "d0", "c0", "q", "bidd", "gtpl", "hsdb", "caswell", "epa", "fema",
                  "ai3", "ccris", "rtecs", "starbld", "str", "sr-", "ab0", "ac-", "ae-", "am", "as-", "bcp", "bp-",
                  "ft-", "nc0", "s0", "st0", "sy0", "tl-", "z-", "w-", "en300", "mcule", "vu0", "idi1", "bim-", "abl")
_QUALIFIER = re.compile(r"\s*[\[(][^\])]*\b(inn|usan|usp|jan|ban|dcf|dcit|mart|who|vandf|latin|spanish|french|"
                        r"german|italian|iso|mi|hsdb|ep|jp|nf)\b[^\])]*[\])]\s*$", re.I)
_REGISTRY_WORDS = re.compile(r"\b(standard|reference|analytical|certified|solution|secondary|grade|mixture|"
                             r"radiolabel\w*|monograph)\b|%", re.I)

def clean_synonym(s):
    """Code filter: the cleaned name if it reads like a drug name (INN, chemical or trade name), else None.
    Registry qualifiers such as 'hymecromonum [INN-Latin]' are stripped to 'hymecromonum'."""
    t = _QUALIFIER.sub("", str(s)).strip()
    low = t.lower()
    if not 4 <= len(t) <= 60:
        return None
    if re.fullmatch(r"\d{2,7}-\d{2}-\d", t):                       # CAS number
        return None
    if re.fullmatch(r"[A-Z]{1,6}[- _]?\d[\w-]*", t):               # codes like NSC 9408, ABC-123, D01234
        return None
    if re.fullmatch(r"[A-Z0-9-]{1,6}", t):                          # short all-caps abbreviations (ambiguous, e.g. 4-MU)
        return None
    if sum(ch.isdigit() for ch in t) > max(3, len(t) // 3):         # mostly digits
        return None
    if low.startswith(_CODE_PREFIXES) and re.search(r"\d", t):     # registry and catalogue ids
        return None
    if _REGISTRY_WORDS.search(t) or "[" in t or "]" in t:
        return None
    if not re.search(r"[A-Za-zÀ-ÿ]{4}", t):                         # needs a real word in it
        return None
    return t

def pubchem_synonyms(drug):
    """PubChem's synonym list for the drug (first matching compound), or [] if unreachable / unknown."""
    url = f"{PUBCHEM}/compound/name/{urllib.parse.quote(drug)}/synonyms/JSON"
    r = _get(url, tries=2, timeout=20)
    if not r:
        return []
    try:
        info = r.json()["InformationList"]["Information"]
        return list(info[0].get("Synonym", [])) if info else []
    except (ValueError, KeyError, IndexError):
        return []

def dedupe(names):
    seen, out = set(), []
    for n in names:
        n = str(n).replace('"', "").strip()
        key = n.lower()
        if n and key not in seen:
            seen.add(key); out.append(n)
    return out

def epmc_hits(name):
    """How many Europe PMC records mention this exact name (None if Europe PMC didn't answer)."""
    r = _get(f"{EPMC}/search", {"query": f'"{name}"', "format": "json", "resultType": "lite", "pageSize": 1}, tries=2)
    try:
        return int(r.json().get("hitCount", 0)) if r else None
    except ValueError:
        return None

def candidate_names(drug, known, raw, max_candidates=40):
    kept = [c for c in map(clean_synonym, raw) if c]
    cands = [n for n in dedupe(kept) if n.lower() not in {k.lower() for k in known}]
    return raw, cands[:max_candidates]

def model_pick(drug, known, cands_with_hits, k):
    """Model chooses from the candidates only; anything it invents is dropped by code. None if no model answer."""
    listing = "\n".join(f"- {n} ({h if h is not None else '?'} Europe PMC records)" for n, h in cands_with_hits)
    got = ask_json(f"""You are building the search name list for a literature review of the drug {drug} in humans.
Names already in the list: {", ".join(known)}.
Candidate names from PubChem, with how many Europe PMC records mention each:
{listing}
Pick at most {k} candidates that a reviewer should search with: the generic name in other languages, common chemical
names used in papers, and trade (brand) names. Leave out salts or forms already covered by a name in the list,
ambiguous abbreviations, names that also mean a different substance, and registry or catalogue codes.
Return JSON: {{"keep": ["exact candidate names"], "why": "one sentence"}}""", label="names: pick synonyms")
    if not isinstance(got, dict):
        return None
    allowed = {n.lower(): n for n, _ in cands_with_hits}
    return [allowed[str(x).lower()] for x in (got.get("keep") or []) if str(x).lower() in allowed][:k]

def build_names():
    known = dedupe([DRUG] + PROFILE.get("names", []) + MANUAL_NAMES)
    sources = {n: ("profile" if n in PROFILE.get("names", []) else "you") for n in known}
    sources[known[0]] = "drug"
    info = {"pubchem_raw": 0, "pubchem_candidates": 0, "used_model": False, "fallback": None}
    names = list(known)
    room = max(0, MAX_NAMES - len(known))
    if AUTO_SYNONYMS and room:
        raw = PUBCHEM_RAW
        raw, cands = candidate_names(DRUG, known, raw)
        info["pubchem_raw"], info["pubchem_candidates"] = len(raw), len(cands)
        if not raw:
            info["fallback"] = "PubChem unreachable or drug not found: using profile names + MANUAL_NAMES"
            print("PubChem gave no synonyms (unreachable, or not a small-molecule name it knows). "
                  "Falling back to the profile names + MANUAL_NAMES.")
        else:
            print(f"PubChem: {len(raw)} synonyms -> {len(cands)} look like names after removing codes. "
                  f"Checking each against Europe PMC...")
            with_hits = []
            for n in cands:
                with_hits.append((n, epmc_hits(n)))
                time.sleep(0.2)
            with_hits = [(n, h) for n, h in with_hits if h != 0]          # names no paper uses are dropped
            with_hits.sort(key=lambda x: -(x[1] or 0))
            picked = model_pick(DRUG, known, with_hits, room) if SYNONYM_MODEL_PASS and with_hits else None
            if picked is not None:
                info["used_model"] = True
                how = "PubChem, picked by model"
            else:
                picked = [n for n, _ in with_hits][:room]                  # no model: most-used names first
                how = "PubChem, most-cited"
            hits = dict(with_hits)
            for n in picked:
                sources[n] = f"{how}, {hits.get(n)} records"
            names = dedupe(known + picked)
    # the notebook asks the reviewer here (confirm_names); the app shows the list for confirmation instead
    return names, {n: sources.get(n, "you") for n in names}, info


# ---------- A. scope guard ----------
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"

def chembl_match(drug):
    """ChEMBL molecule whose preferred name or synonym is the drug (covers biologics PubChem may miss).
    Returns a dict for a match, {} if ChEMBL answered with no match, None if ChEMBL didn't answer."""
    r = _get(f"{CHEMBL}/molecule/search.json", {"q": drug, "limit": 10}, tries=2, timeout=20)
    if not r:
        return None
    try:
        mols = r.json().get("molecules") or []
    except ValueError:
        return None
    want = drug.strip().lower()
    for m in mols:
        names = [(m.get("pref_name") or "").lower()] + [(x.get("molecule_synonym") or "").lower()
                                                         for x in (m.get("molecule_synonyms") or [])]
        if want in names:
            return {"chembl_id": m.get("molecule_chembl_id"), "max_phase": m.get("max_phase"),
                    "type": m.get("molecule_type"), "name": m.get("pref_name")}
    return {}

CLINICAL_WORDS = sorted({k for ks in QUESTION_KEYWORDS.values() for k in ks if len(k) > 3} | {
    "patient", "clinical", "trial", "drug", "medicine", "treatment", "therapy", "efficacy", "pharmacolog", "pregnan",
    "child", "paediatric", "pediatric", "elderly", "mechanism", "indication", "approved", "formulation", "study",
    "studies", "human", "volunteer", "disease", "contraindicat", "overdose", "prescri", "regulat"})

def code_on_topic(text, names=None):
    """Light code check, used only when the model can't answer: mentions the drug or a clinical word."""
    low = str(text).lower()
    return any(n.lower() in low for n in (names or [DRUG])) or any(w in low for w in CLINICAL_WORDS)

def _as_bool(v):
    if isinstance(v, str):
        return {"true": True, "yes": True, "false": False, "no": False}.get(v.strip().lower())
    return v if isinstance(v, bool) else None

def _terms(xs, n):
    out = []
    for x in xs or []:
        x = str(x).replace('"', "").strip()
        if 2 < len(x) <= 40 and x.lower() not in [o.lower() for o in out]:
            out.append(x)
    return out[:n]

QWORD_STOP = set("what which when where were was have has had been given reported people patients person does there "
                 "their about with from into this that these those than more most much many some used using use any "
                 "and the for how who why are can could should would".split())

def fallback_terms(question, names):
    """No model: the question's own content words become its keywords and search terms."""
    low_names = " ".join(names).lower()
    ws = [w for w in re.findall(r"[a-z][a-z-]{3,}", question.lower()) if w not in QWORD_STOP and w not in low_names]
    ws = list(dict.fromkeys(ws))
    return ws[:5], ws[:12]

def scope_check(drug, questions, pubchem_found, chembl):
    """One model request: is the drug a real drug/compound, is each question about its evidence, and search terms
    for question keys the tools cell has no keywords for. Code makes the final call (see below)."""
    qlist = "\n".join(f"- {k}: {v}" for k, v in questions.items())
    got = ask_json(f"""You are the scope guard for a tool that reviews the published evidence on drugs and pharmaceutical
compounds (approved, withdrawn, old, investigational, natural products and biologics).
1. Is "{drug}" a drug, medicine, pharmaceutical or biologically active compound that could have a clinical or
pharmacological literature? Foods, dishes, people, jobs, places, sports, vehicles, everyday objects and general topics
are NOT. Obscure, old, regional or investigational compounds ARE in scope: when unsure, say true.
2. For each question: is it about this compound's evidence (clinical use, safety, adverse events, dosing,
pharmacokinetics, interactions, efficacy, mechanism, special populations, history or regulation)? Comparisons with
other treatments are in scope. Also give up to 6 Europe PMC search terms and up to 12 short lowercase keywords likely
to appear in passages that answer it (do not include the drug's names).
Questions:
{qlist}
Return JSON: {{"drug_ok": true, "kind": "approved drug|investigational drug|natural compound|biologic|chemical|not a drug or compound",
"why": "max 15 words", "questions": {{"<key>": {{"on_topic": true, "why": "max 15 words", "search_terms": [], "keywords": []}}}}}}""",
                   label="scope guard")
    got = got if isinstance(got, dict) else {}
    model_drug = _as_bool(got.get("drug_ok"))
    registry = bool(pubchem_found or chembl)
    if registry:
        drug_ok, why = True, "found in " + " and ".join(x for x, ok in [("PubChem", pubchem_found), ("ChEMBL", chembl)] if ok)
    elif model_drug is True:
        drug_ok, why = True, f"not in PubChem/ChEMBL, but the model judged it to be a drug or compound ({got.get('kind', '?')}): {got.get('why', '')}"
    elif model_drug is False:
        drug_ok, why = False, f"not in PubChem or ChEMBL, and the model says: {got.get('why') or got.get('kind')}"
    else:
        drug_ok, why = None, "not in PubChem or ChEMBL (or they couldn't be reached), and no model answer"
    qres = {}
    for k, text in questions.items():
        a = (got.get("questions") or {}).get(k) or {}
        on = _as_bool(a.get("on_topic"))
        by = "model"
        if on is None:
            on, by = code_on_topic(text, [drug] + PROFILE.get("names", []) + MANUAL_NAMES), "code (no model answer)"
        fs, fk = fallback_terms(text, [drug] + PROFILE.get("names", []))
        qres[k] = {"on_topic": on, "by": by, "why": str(a.get("why") or "")[:120],
                   "search_terms": _terms(a.get("search_terms"), 6) or fs,
                   "keywords": [t.lower() for t in _terms(a.get("keywords"), 12)] or fk}
    return {"drug": drug, "questions": dict(questions), "drug_ok": drug_ok, "drug_why": why,
            "kind": got.get("kind"), "chembl": chembl, "pubchem": pubchem_found, "question_checks": qres, "time": now()}


# =====================================================================================================================
# Run setup for the app (notebook cell 4b's module-level steps, as functions with no input() prompts)
# =====================================================================================================================
BASE_QUESTION_KEYWORDS = {k: list(v) for k, v in QUESTION_KEYWORDS.items()}
_SEARCH_DOC = search_europepmc.__doc__


def _scratch_state():
    """Holds model calls and trace lines made before a run is open (scope check, name picking); start_run keeps them."""
    return {"meta": {}, "calls": [], "trace": []}


STATE = _scratch_state()


def scope_refusals(scope):
    """The scope guard's verdict as plain messages for the reviewer (empty list = in scope). Notebook: guard_fail()."""
    if not scope:
        return []
    msgs = []
    drug = scope["drug"]
    if scope["drug_ok"] is False:
        msgs.append(f'"{drug}" does not look like a drug or pharmaceutical compound ({scope["drug_why"]}).')
    elif scope["drug_ok"] is None:
        msgs.append(f'"{drug}" could not be confirmed as a drug or compound ({scope["drug_why"]}). Check the spelling.')
    off = {k: c for k, c in scope["question_checks"].items() if not c["on_topic"]}
    if off:
        msgs.append("These questions aren't about the drug's evidence: " + "; ".join(
            f'"{scope["questions"][k]}" ({c["why"] or c["by"]})' for k, c in off.items()))
    return msgs


def check_scope(drug, templates=None):
    """Scope guard for a new drug: PubChem, ChEMBL and one model request. Returns the SCOPE dict, with 'refusals'."""
    global SCOPE, PUBCHEM_RAW, STATE, _ACTIVE
    with LOCK:
        set_drug(drug, templates)
        if STATE.get("meta", {}).get("run"):                    # a run is open: keep setup calls out of it
            STATE = _scratch_state()
        _ACTIVE = None
        CURRENT["agent"] = "Scope guard"
        PUBCHEM_RAW = pubchem_synonyms(DRUG)
        SCOPE = scope_check(DRUG, QUESTIONS, bool(PUBCHEM_RAW), chembl_match(DRUG))
        SCOPE["refusals"] = scope_refusals(SCOPE)
        SCOPE["pubchem_raw"] = PUBCHEM_RAW
        STATE["trace"].append({"time": now(), "agent": "Scope guard", "model": CURRENT["model"], "action": "checked",
                               "detail": {k: v for k, v in SCOPE.items() if k not in ("question_checks", "pubchem_raw")}})
        CURRENT["agent"] = "Setup"
        return SCOPE


def _use_scope(scope):
    """Make a scope check (possibly from another browser tab's turn) the current one."""
    global SCOPE, PUBCHEM_RAW, STATE, _ACTIVE
    if scope is None:
        return
    set_drug(scope["drug"], scope["questions"])
    SCOPE, PUBCHEM_RAW = scope, scope.get("pubchem_raw") or []
    if STATE.get("meta", {}).get("run"):
        STATE = _scratch_state()
    _ACTIVE = None


def override_scope(scope, reason="overridden by reviewer"):
    """The reviewer overrides a refusal; the override is saved with the run."""
    scope["overridden"] = reason
    return scope


def apply_question_keywords(scope):
    """Cell 4b, part B: question keys the tools section doesn't know get keywords and search terms from the scope check."""
    global QUESTION_KEYWORDS, EXTRA_SCOUT_TERMS, PASSAGE_KEYWORDS
    QUESTION_KEYWORDS = {k: list(v) for k, v in BASE_QUESTION_KEYWORDS.items()}
    EXTRA_SCOUT_TERMS = {}
    for k, c in ((scope or {}).get("question_checks") or {}).items():
        if k not in QUESTION_KEYWORDS:
            QUESTION_KEYWORDS[k] = c["keywords"]
            EXTRA_SCOUT_TERMS[k] = [f'"{t}"' if " " in t else t for t in c["search_terms"]]
    for k, text in QUESTIONS.items():                          # no scope check (e.g. an old run): the question's words
        if k not in QUESTION_KEYWORDS:
            QUESTION_KEYWORDS[k] = fallback_terms(text, [DRUG] + PROFILE.get("names", []))[1]
    PASSAGE_KEYWORDS = sorted({kw for q in QUESTIONS for kw in QUESTION_KEYWORDS.get(q, [])} |
                              {"patients", "volunteers", "subjects", "clinical", "trial"})


def suggest_names(scope=None):
    """Cell 4b, part C, steps 1-4: the candidate name list and where each name came from. The reviewer confirms it."""
    with LOCK:
        _use_scope(scope)
        CURRENT["agent"] = "Setup"
        return build_names()


def _apply_names(names, sources=None, info=None):
    global NAMES, NAME_SOURCES, NAME_INFO, DRUG_TERMS, ENRICH_TITLE_TERMS
    NAMES = dedupe([DRUG] + [str(n) for n in names or [] if str(n).strip()])   # the drug's own name is always searched
    NAME_SOURCES = {n: (sources or {}).get(n, "you") for n in NAMES}
    NAME_INFO = info or {}
    DRUG_TERMS = dedupe(NAMES + MATCH_TERMS)                   # terms that count as "the paper names the drug"
    ENRICH_TITLE_TERMS = dedupe(NAMES + ENRICH_TERMS)
    search_europepmc.__doc__ = _SEARCH_DOC.replace(            # the search tool's example uses this drug's names
        'hymecromone OR "4-methylumbelliferone"', " OR ".join(f'"{n}"' if " " in n or "-" in n else n for n in NAMES[:2]))
    apply_question_keywords(SCOPE)


def _read_state(path):
    s = json.load(open(path))
    for k, v in new_state().items():
        s.setdefault(k, v)
    s.setdefault("asks", [])
    return s


def run_drug(data):
    """Which drug a saved run is for (v4.2 runs store it; older runs only have a run name like 'hymecromone_v4')."""
    meta = (data or {}).get("meta") or {}
    return meta.get("drug") or re.sub(r"_v\d+$", "", str(meta.get("run") or "")).replace("_", " ").strip()


def _open_run():
    """One saved run per drug and mode (as in the notebook). Reuses a run already open in this process."""
    global STATE, LOADED_FROM, RUN_DIR, STATE_FILE, LIBRARY_DIR, INBOX_DIR
    RUN_DIR = f"{OUT_DIR}/{RUN_NAME}_{MODEL_MODE}"
    STATE_FILE, LIBRARY_DIR = f"{RUN_DIR}/state.json", f"{RUN_DIR}/library"
    INBOX_DIR = f"{LIBRARY_DIR}/inbox"
    os.makedirs(INBOX_DIR, exist_ok=True)
    key = (RUN_NAME, MODEL_MODE)
    if key not in _RUNS:
        state, src = None, None
        if os.path.exists(STATE_FILE):
            state, src = _read_state(STATE_FILE), STATE_FILE
        elif os.path.exists(SEED_FILE):
            try:
                seed = _read_state(SEED_FILE)
                if run_name_for(run_drug(seed) or "?") == RUN_NAME:
                    state, src = seed, SEED_FILE
            except (ValueError, OSError):
                pass
        if state is None:
            state = new_state()
            state["asks"] = []
        _RUNS[key] = (state, src)
    STATE, LOADED_FROM = _RUNS[key]
    CURRENT["agent"] = "Setup"


def start_run(names, sources=None, info=None, scope=None):
    """The reviewer has confirmed the names: open (or create) this drug's run and save the scope check and names."""
    global _ACTIVE
    with LOCK:
        _use_scope(scope)
        pending = STATE if not STATE.get("meta", {}).get("run") else _scratch_state()
        _apply_names(names, sources, info)
        _open_run()
        STATE["calls"] += pending.get("calls", [])
        STATE["trace"] += pending.get("trace", [])
        if SCOPE:
            STATE["meta"]["scope"] = {k: v for k, v in SCOPE.items() if k != "pubchem_raw"}
            if SCOPE.get("overridden"):
                log("Scope guard", SCOPE["overridden"], SCOPE.get("refusals"))
        STATE["meta"].update({"drug": DRUG, "questions": QUESTIONS})
        STATE["meta"]["names"] = {"drug": DRUG, "names": NAMES, "sources": NAME_SOURCES, "info": NAME_INFO, "time": now()}
        log("Setup", "drug names confirmed", STATE["meta"]["names"])
        save_state()
        _ACTIVE = None
        return STATE


def config():
    """Everything needed to rebuild the current run with activate(), with no network or model calls."""
    scope = {k: v for k, v in SCOPE.items() if k != "pubchem_raw"} if SCOPE else None
    return {"mode": MODEL_MODE, "drug": DRUG, "templates": dict(QUESTIONS), "scope": scope,
            "names": list(NAMES), "sources": dict(NAME_SOURCES), "info": dict(NAME_INFO)}


def activate(cfg):
    """Switch the module to a saved config (the app calls this on every rerun, so each browser tab keeps its own drug)."""
    global SCOPE, _ACTIVE
    key = json.dumps(cfg, sort_keys=True, default=str)
    with LOCK:
        if key == _ACTIVE:
            return
        set_mode(cfg["mode"])
        set_drug(cfg["drug"], cfg.get("templates"))
        SCOPE = cfg.get("scope")
        _apply_names(cfg.get("names") or [], cfg.get("sources"), cfg.get("info"))
        _open_run()
        _ACTIVE = key


def load_run_data(data):
    """Replace the current run with an uploaded state.json, if it is a run for the same drug. Returns a note."""
    if not (isinstance(data, dict) and "ledger" in data and "records" in data):
        raise ValueError("it has no evidence ledger or paper records")
    other = run_drug(data)
    if other and run_name_for(other) != RUN_NAME:
        raise ValueError(f'that run is for "{other}", not "{DRUG}". Start a new drug and type "{other}" to load it')
    with LOCK:
        for k, v in new_state().items():
            data.setdefault(k, v)
        data.setdefault("asks", [])
        STATE.clear(); STATE.update(data)
        save_state()
    mode = (data.get("meta") or {}).get("mode")
    return (f"Note: this run was made in {MODE_LABELS.get(mode, mode)} mode; new answers will come from "
            f"{MODE_LABELS[MODEL_MODE]}.") if mode and mode != MODEL_MODE else ""


def show_answer(entry):
    """Notebook: displays the answer card. Here: a text summary (the app renders answer_html itself)."""
    print(("REFUSED: " if entry.get("refused") else "") + str(entry.get("answer") or entry.get("missing")))

# ---- the tool-calling agent loop (notebook cell 5) ----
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


# ---- triage helpers (notebook cell 7) ----
HUMAN_WORDS = ["patients", "patient", "volunteers", "subjects", "man", "women", "men", "clinical", "children"]

def names_drug(rec):
    text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
    return any(n.lower() in text for n in DRUG_TERMS)   # v4.2: names + profile match_terms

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


# ---- Sceptic checks (notebook cell 11) ----
ISSUES = {  # what the Sceptic agent may raise (anything else is ignored); severity decides the fact's status
    "duplicate_of": "major", "conflicts_with": "major", "animal_not_human": "major", "per_kg_vs_total": "major",
    "not_about_drug": "major", "overstated": "major", "single_small_study": "minor", "dose_unclear": "minor"}

REVIEW_WORDS = re.compile(r"\b(review|overview|appraisal|meta-analys[ie]s|we summari[sz]e|this article (discusses|summari[sz]es)|"
                          r"current evidence|state of the art|perspective)\b", re.I)
CITED_RESULT = re.compile(r"\b(a|an|one|another|previous|earlier|recent|prior)\s+(\w+\s+){0,3}(trial|study|studies|report)s?\s+"
                          r"(\w+\s+){0,4}(reported|showed|found|demonstrated|observed)\b|\b(has|have) been (reported|well tolerated|shown)\b", re.I)

def is_second_hand(rec, f):
    """v4.1: a fact counts as second-hand if the Reader says so, if the paper looks like a review (metadata, title or
    the start of the abstract), or if the fact/quote describes another study's result. Missing a review title alone
    let a review's trial result count as first-hand in the dev run, so three signals are used instead of one."""
    if f.get("first_hand") is False or f.get("study_type") == "review":
        return True
    if "Review" in str(rec.get("pub_types")):
        return True
    if REVIEW_WORDS.search(f"{rec.get('title') or ''} {(rec.get('abstract') or '')[:600]}"):
        return True
    return bool(CITED_RESULT.search(f"{f.get('fact') or ''} {f.get('quote') or ''}"))

def dose_arithmetic_ok(f):
    """Each mg/day value must follow from the written dose: a number in it (in mg, or g x 1000), times 1-4 doses a day."""
    targets = [v for v in (f.get("dose_mg_per_day"), f.get("dose_mg_per_day_max")) if v is not None]
    if not targets:
        return None
    nums = [float(x) for x in numbers(f.get("dose"))]
    ok = lambda t: any(abs(t - x * u * k) < 0.5 for x in nums for u in (1, 1000) for k in (1, 2, 3, 4))
    return all(ok(t) for t in targets)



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

def qtext(q):
    """A brief question's wording (a loaded run's briefing may use questions that differ from the current ones)."""
    return QUESTIONS.get(q) or (STATE.get("meta", {}).get("questions") or {}).get(q) or q

def render_briefing():
    """The briefing as (html, text). Used by the notebook and by the Streamlit app."""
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
            f'<div style="margin:14px 0 6px;font-size:14px;font-weight:700">{_e(qtext(q))} '
            f'<span style="display:inline-block;margin-left:6px;padding:1px 8px;border-radius:9px;font-size:11px;color:{fg};'
            f'background:{bg}">{a["confidence"]} confidence</span></div>'
            f'<div>{_e(a["answer"])}</div><ul style="margin:6px 0 4px 18px;padding:0">{pts}</ul>{extra}'
            + (f'<div style="font-size:12px;color:#555"><i>{_e(a["caveat"])}</i></div>' if a["caveat"] else "")
            + (f'<div style="font-size:12px;color:#8a5a00;margin-top:4px"><b>Still missing:</b> {_e("; ".join(gaps))}</div>' if gaps else "")
            + changed)
        text_lines += [f"\n{qtext(q)} [{a['confidence']} confidence]", f"  {a['answer']}"] + qlines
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


# ---- Investigator (notebook cell 13) ----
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
"first_hand": true if this paper's own study, false if reporting another study's result,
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
                    "status": "verified", "issues": [], "overlap": overlap(f.get("quote") or "", source_text(rec)), "added": now(),
                    "first_hand": f.get("first_hand") is not False}
            if is_second_hand(rec, fact):                          # v4.1: same second-hand check as the Sceptic
                fact["secondary"] = True
                fact["issues"].append(("code", "second-hand: reported from another study, check the original", "minor"))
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

def ask(question, max_new_papers=3, search=True, show=True, force=False):
    """Ask anything about the drug. Answers from the ledger and pool first; investigates (searches, reads) only if needed.
    v4.2: off-topic questions (e.g. "french fries") are refused before any search; force=True overrides."""
    banner("Investigator", question)
    CURRENT["agent"] = "Investigator"
    plan = ask_json(f"""A reviewer asks about {DRUG} (also known as {", ".join(NAMES[:6])}): "{question}"
First decide if the question is in scope: is it about {DRUG} as a drug or compound (clinical use, safety, adverse
events, dosing, pharmacokinetics, interactions, efficacy, mechanism, special populations, history, regulation, or the
papers about it)? Comparisons with other treatments are in scope. Unrelated topics (food, sport, people, general
knowledge, requests to do something else) are not. When unsure, say true.
Then give search help. Return JSON: {{"in_scope": true/false, "why": "max 15 words",
"keywords": [up to 6 words or short phrases, include synonyms], "needs_human_data": true/false}}""",
                    label="investigator: plan")
    in_scope = _as_bool(plan.get("in_scope")) if isinstance(plan, dict) else None
    scope_by = "model"
    if in_scope is None:                                     # no model answer: light code check instead
        in_scope, scope_by = code_on_topic(question, NAMES), "code"
    if SCOPE_GUARD and not in_scope and not force and not ALLOW_OUT_OF_SCOPE:
        why = str(plan.get("why") or "") if isinstance(plan, dict) else ""
        entry = {"time": now(), "question": question, "model": CURRENT["model"], "refused": True,
                 "steps": [f"scope guard ({scope_by}): refused before any search"], "added_papers": [], "answer": None,
                 "missing": f"This question doesn't look like it is about {DRUG}'s evidence"
                            + (f" ({why})" if why else "") + f". This tool only answers questions about {DRUG}. "
                            "If it is relevant, ask again with force=True.", "cites": []}
        STATE["asks"].append(entry)
        log("Scope guard", "question refused", {"question": question, "by": scope_by, "why": why})
        save_state()
        print(f"Refused by the scope guard ({scope_by}): {why}")
        if show:
            show_answer(entry)
        return entry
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
    """The answer card as HTML (used in the notebook and in the Streamlit app)."""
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
    if entry.get("refused"):                                   # v4.2: scope guard
        body = f'<div style="font-size:14px;color:#c62828"><b>Out of scope.</b> {e(entry["missing"])}</div>'
    else:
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
