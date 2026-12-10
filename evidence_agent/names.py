"""Every name a compound is known by (PubChem and ChEMBL, fetched in parallel), cleaned of registry codes and
catalogue entries by code. No per-name searches, so the list comes back in seconds. The client ticks which to use."""
import re

from . import net
from .sources import pubchem_synonyms, chembl_match, pubchem_structure

_CODE_PREFIXES = ("unii", "chembl", "chebi", "dtxsid", "dtxcid", "nsc", "akos", "mfcd", "zinc", "schembl", "bdbm",
                  "einecs", "ec ", "cas", "smr", "mls", "brd", "kbio", "spectrum", "prestwick", "bspbio", "ccg", "ncgc",
                  "tox21", "nci", "inchi", "wln", "brn", "lopac", "opera", "hms", "pubchem", "dsstox", "ksc", "ls-",
                  "hy-", "cs-", "sbi-", "db0", "d0", "c0", "q", "bidd", "gtpl", "hsdb", "caswell", "epa", "fema",
                  "ai3", "ccris", "rtecs", "starbld", "str", "sr-", "ab0", "ac-", "ae-", "am", "as-", "bcp", "bp-",
                  "ft-", "nc0", "s0", "st0", "sy0", "tl-", "z-", "w-", "en300", "mcule", "vu0", "idi1", "bim-", "abl")
_QUALIFIER = re.compile(r"\s*[\[(][^\])]*\b(inn|usan|usp|jan|ban|dcf|dcit|mart|who|vandf|latin|spanish|french|"
                        r"german|italian|iso|mi|hsdb|ep|jp|nf)\b[^\])]*[\])]\s*$", re.I)
_REGISTRY_WORDS = re.compile(r"\b(standard|reference|analytical|certified|solution|secondary|grade|mixture|"
                             r"radiolabel\w*|monograph|pharmaceutical secondary)\b|%", re.I)
_NON_LATIN = re.compile(r"[^\W\d_A-Za-zÀ-ÿ]")
# ChEMBL synonym types that are names people use (research codes are kept too: papers use them)
_CHEMBL_USED = {"INN", "USAN", "BAN", "JAN", "TRADE_NAME", "FDA", "USP", "DCF", "MERCK_INDEX", "RESEARCH_CODE", "OTHER", "ATC"}
_CHEMBL_DEFAULT_TICK = {"INN", "USAN", "BAN", "JAN", "TRADE_NAME"}


def name_key(s):
    """Comparison key: case, spacing and punctuation removed. '7-Hydroxy-2H-X' and '7HYDROXY2HX' share a key."""
    return re.sub(r"[\W_]+", "", str(s or "").lower())


def readability(s):
    """Higher for the form a person would write: mixed case, with its spaces and punctuation."""
    t = str(s)
    return (2 * (t != t.upper() and t != t.lower()) + (t != t.upper()) + bool(re.search(r"[\s\-,()]", t)), -len(t))


# Registry marks that are not part of a name: '(Salt/Mix)', '(TN)', and form words such as 'free base' or 'anhydrous'
_MARKS = re.compile(r"\s*\((?:salt/mix|tn|van|8ci|9ci|ban|usan|inn|jan)\)\s*$", re.I)
_FORM_WORDS = re.compile(r"(?:[\s,]+(?:free(?:\s+(?:base|acid))?|anhydrous|anhydrate|hydrate|monohydrate|"
                         r"dihydrate|racemic|racemate))+\s*$", re.I)
SALT_WORDS = re.compile(r"\b(sodium|potassium|calcium|magnesium|lithium|zinc|hydrochloride|hcl|hydrobromide|"
                        r"sulfate|sulphate|mesylate|mesilate|maleate|fumarate|tartrate|citrate|acetate|phosphate|"
                        r"besylate|tosylate|succinate|lactate|bromide|chloride|nitrate|salt|ester)\b", re.I)


def registry_marks(s):
    """(name without registry marks, True if the registry marked it as a salt or mixture name)."""
    t = str(s or "").strip()
    salt = bool(re.search(r"\(salt/mix\)", t, re.I))
    for _ in range(3):
        t2 = _FORM_WORDS.sub("", _MARKS.sub("", t)).strip().rstrip("-;,:. ").strip()
        if t2 == t:
            break
        t = t2
    return t, salt


def clean_synonym(s):
    """The cleaned name if it reads like a drug name (INN, chemical, trade or other-script name), else None.
    'xyzonum [INN-Latin]' becomes 'xyzonum'; trailing ';' and CAS-index '.beta.' are tidied."""
    t = _QUALIFIER.sub("", registry_marks(s)[0]).strip().strip('"')
    t = re.sub(r"\.(alpha|beta|gamma|delta|omega|dl|d|l)\.", r"\1", t, flags=re.I)   # CAS index style '.beta.'
    t = re.sub(r"[\s;,:.]+$", "", t).strip()
    low = t.lower()
    non_latin = bool(_NON_LATIN.search(t))                         # Cyrillic, CJK, Greek, Arabic... scripts
    if not (2 if non_latin else 4) <= len(t) <= 60:
        return None
    if re.fullmatch(r"\d{2,7}-\d{2}-\d", t):                       # CAS number
        return None
    if re.fullmatch(r"[A-Z]{1,6}[- _]?\d[\w-]*", t):               # codes like NSC 9408, ABC-123, D01234
        return None
    if re.fullmatch(r"[A-Z0-9-]{1,6}", t):                          # short all-caps abbreviations (ambiguous)
        return None
    if sum(ch.isdigit() for ch in t) > max(3, len(t) // 3):         # mostly digits
        return None
    if low.startswith(_CODE_PREFIXES) and re.search(r"\d", t):     # registry and catalogue ids
        return None
    if t == t.upper() and not re.search(r"[\s\-,()'\[\]]", t) and re.search(r"[A-Z]{3}\d+[A-Z]|\d[A-Z]{3}", t) \
            and len(t) >= 10:                                       # index form run together: 7HYDROXY4METHYLX
        return None
    if _REGISTRY_WORDS.search(t) or "[" in t or "]" in t:
        return None
    if not (re.search(r"[A-Za-zÀ-ÿ]{4}", t) or re.search(r"[^\W\d_A-Za-zÀ-ÿ]{2}", t)):
        return None
    return t


def gather_names(drug, deadline_s=20):
    """All known names for the compound, cleaned. Returns {"names": [{"name", "source", "tick"}], "pubchem_found",
    "chembl", "structure"} (structure: sources.pubchem_structure, for the scope guard). PubChem and ChEMBL are asked at the same time; the step never takes much longer than deadline_s."""
    drug = re.sub(r"\s+", " ", str(drug)).strip()
    pubchem, chembl, structure = net.parallel(lambda f: f(drug), [pubchem_synonyms, chembl_match, pubchem_structure],
                                              deadline_s=deadline_s)
    pubchem = pubchem or []
    out, seen = [{"name": drug, "source": "the name you typed", "tick": True, "kind": "typed"}], {name_key(drug): 0}

    def add(name, source, tick, kind=None, salt_form=False):
        """Same name in another case or punctuation: keep one entry, in its most readable form."""
        if not name:
            return
        k = name_key(name)
        if k in seen:
            old = out[seen[k]]
            if old["kind"] != "typed" and readability(name) > readability(old["name"]):
                old["name"] = name
            old["tick"] = old["tick"] or tick
            old["salt_form"] = old.get("salt_form", False) or salt_form
            old.setdefault("variants", []).append(name)
            return
        seen[k] = len(out)
        out.append({"name": name, "source": source, "tick": tick, "kind": kind, "salt_form": salt_form})

    for item in (chembl or {}).get("synonyms") or []:
        name, kind = item[0], str(item[1] or "OTHER").upper()
        salt = len(item) > 2 and bool(item[2])
        if kind not in _CHEMBL_USED:
            continue
        name = str(name).strip()
        cleaned = name if kind == "RESEARCH_CODE" and 3 <= len(name) <= 20 else clean_synonym(name)
        add(cleaned, "ChEMBL " + kind.lower().replace("_", " ") + (" (salt form)" if salt else ""),
            kind in _CHEMBL_DEFAULT_TICK, kind, salt)
    first_pubchem = 0
    for raw in pubchem:
        for part in re.split(r"\s*;\s*", str(raw)):                 # 'X sodium ;Y' is two names
            c = clean_synonym(part)
            salt = registry_marks(part)[1]
            if c and name_key(c) not in seen:
                first_pubchem += 1
                add(c, "PubChem" + (" (salt/mixture record)" if salt else ""), not chembl and first_pubchem <= 3,
                    salt_form=salt)
            elif c:
                add(c, "PubChem", False, salt_form=salt)
    return {"names": out, "pubchem_found": bool(pubchem), "chembl": chembl, "pubchem_count": len(pubchem),
            "structure": structure or {"status": "failed"}}


# ---------- sorting the names: code first, then one batched model request ----------
CLASSES = {"generic": "Generic and common names", "trade": "Trade names", "foreign": "Other languages and scripts",
           "chemical": "Chemical names", "abbreviation": "Abbreviations", "code": "Research codes",
           "related": "Related substances (salts, esters, derivatives)", "junk": "Excluded: not a usable name"}
TICK_BY_DEFAULT = {"typed", "generic", "trade"}
MAX_DEFAULT_TICKS = 15        # a common medicine has hundreds of registry names: only the core ones are pre-ticked
_OFFICIAL = {"INN", "USAN", "BAN", "JAN", "DCF", "USP"}
_CHEMBL_CLASS = {"INN": "generic", "USAN": "generic", "BAN": "generic", "JAN": "generic", "DCF": "generic",
                 "USP": "generic", "TRADE_NAME": "trade", "RESEARCH_CODE": "code"}
_CHEM = re.compile(r"\d[,\d]*-|\b(?:\d?h-)|(yl|one|ol|ene|ane|ide|ate|ine|oic|ic acid)\b|benzo|pyran|chromen|"
                   r"hydroxy|methyl|ethyl|amino|oxo|phenyl|cyclo|carbox", re.I)


def guess_class(entry):
    """Code-only class, used when the model gives no answer."""
    n, kind = entry["name"], str(entry.get("kind") or "").upper()
    if entry.get("kind") == "typed":
        return "typed"
    if kind in _CHEMBL_CLASS:
        return _CHEMBL_CLASS[kind]
    if _NON_LATIN.search(n):
        return "foreign"
    if re.fullmatch(r"[A-Z0-9-]{2,8}", n):
        return "abbreviation"
    if _CHEM.search(n) and (re.search(r"\d", n) or len(n) > 18):
        return "chemical"
    return "generic" if len(n.split()) == 1 else "chemical"


def classify_names(llm, drug, entries, batch=150, deadline_s=120):
    """Sort the names into CLASSES with one model request per 150 names (usually one in all), run in parallel.
    The model only labels names it was given; code keeps every name, so the client can restore any. Adds "cls",
    "cls_by", sets "tick" from the class, and marks one representative among the chemical names."""
    rest = [e for e in entries if e.get("kind") != "typed"]
    if getattr(llm, "time_scale", 1) > 1:
        batch = min(batch, 60)                 # a slower model (Final mode): smaller requests
    chunks = [rest[i:i + batch] for i in range(0, len(rest), batch)]

    def one(chunk):
        listing = "\n".join(f"N{i} | {e['name']}" for i, e in enumerate(chunk, 1))
        got = llm.json(f"""These are synonyms listed for the compound "{drug}" in chemical registries. Registries mix real
names with catalogue labels, depositor notes and other substances. Sort each one into exactly one class:
- generic: nonproprietary names (INN, USAN, BAN, JAN) and the everyday names researchers use for this substance
- trade: brand or proprietary product names
- foreign: a generic name spelled for another language, or written in another script
- chemical: systematic, IUPAC, CAS-index or semi-systematic chemical names of this same substance
- abbreviation: short forms and acronyms
- code: research or development codes that papers cite (letters plus digits)
- related: a name that itself names a salt, ester, hydrate, isotope-labelled form or derivative (e.g. contains
  "sodium", "hydrochloride", "ester"). A medicine's common or brand name is generic or trade even when the registry
  lists it under the salt form the medicine is sold as.
- junk: not a usable name for this substance: catalogue or depositor labels, product numbers, list fragments,
  several names run together, or a different substance
NAMES:
{listing}
Return JSON with only the N labels: {{"generic": [], "trade": [], "foreign": [], "chemical": [], "abbreviation": [],
"code": [], "related": [], "junk": []}}""", label="names: sort", agent="Planner")
        return got if isinstance(got, dict) else None

    answers = net.parallel(one, chunks, deadline_s=deadline_s * getattr(llm, "time_scale", 1), workers=2) if (llm and chunks) else [None] * len(chunks)
    for chunk, got in zip(chunks, answers):
        labels = {}
        for cls, ids in (got or {}).items():
            if cls in CLASSES and isinstance(ids, list):
                for x in ids:
                    m = re.fullmatch(r"N?(\d+)", str(x).strip(), re.I)
                    if m and 0 < int(m.group(1)) <= len(chunk):
                        labels.setdefault(int(m.group(1)) - 1, cls)
        for i, e in enumerate(chunk):
            if i in labels:
                e["cls"], e["cls_by"] = labels[i], "model"
            else:
                e["cls"], e["cls_by"] = guess_class(e), "code"
            if e["cls"] == "related" and not SALT_WORDS.search(e["name"]):
                e["cls"], e["cls_by"] = "generic", e["cls_by"] + ", code: a salt form's common name"
            kind = str(e.get("kind") or "").upper()
            if kind in ("INN", "USAN", "BAN", "JAN", "TRADE_NAME") and e["cls"] == "junk":
                e["cls"], e["cls_by"] = _CHEMBL_CLASS[kind], "ChEMBL"      # an official name is never excluded
    for e in entries:
        if e.get("kind") == "typed":
            e["cls"], e["cls_by"] = "typed", "you"
        e["tick"] = e["cls"] in TICK_BY_DEFAULT and not (
            e["cls"] == "generic" and e.get("kind") != "typed" and re.search(r"\d|\bacid\b|\b(?:mono|di|tri)?hydr", e["name"], re.I))
        e["representative"] = False
    # at most MAX_DEFAULT_TICKS pre-ticked: the typed name, official names (INN, USAN...), the model's generic names,
    # ChEMBL trade names, then other trade names; shorter names first within each. The rest stay listed, unticked.
    def rank(k_e):
        k, e = k_e
        kind = str(e.get("kind") or "").upper()
        tier = (0 if e["cls"] == "typed" else 1 if kind in _OFFICIAL else 2 if e["cls"] == "generic" else
                3 if kind == "TRADE_NAME" else 4)
        return tier, len(e["name"]), k
    ticked = sorted((x for x in enumerate(entries) if x[1]["tick"]), key=rank)
    for _, e in ticked[MAX_DEFAULT_TICKS:]:
        e["tick"] = False
    chem = [e for e in entries if e["cls"] == "chemical"]
    if chem:                      # the shortest readable chemical name stands for the rest
        rep = max(chem, key=lambda e: (e["name"] != e["name"].upper(), -len(e["name"])))
        rep["representative"] = rep["tick"] = True
    return entries
