"""Every name a compound is known by (PubChem and ChEMBL, fetched in parallel), cleaned of registry codes and
catalogue entries by code. No per-name searches, so the list comes back in seconds. The client ticks which to use."""
import re

from . import net
from .sources import pubchem_synonyms, chembl_match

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


def clean_synonym(s):
    """The cleaned name if it reads like a drug name (INN, chemical, trade or other-script name), else None.
    'xyzonum [INN-Latin]' becomes 'xyzonum'."""
    t = _QUALIFIER.sub("", str(s or "")).strip().strip('"')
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
    if _REGISTRY_WORDS.search(t) or "[" in t or "]" in t:
        return None
    if not (re.search(r"[A-Za-zÀ-ÿ]{4}", t) or re.search(r"[^\W\d_A-Za-zÀ-ÿ]{2}", t)):
        return None
    return t


def gather_names(drug, deadline_s=20):
    """All known names for the compound, cleaned. Returns {"names": [{"name", "source", "tick"}], "pubchem_found",
    "chembl"}. PubChem and ChEMBL are asked at the same time; the step never takes much longer than deadline_s."""
    drug = re.sub(r"\s+", " ", str(drug)).strip()
    pubchem, chembl = net.parallel(lambda f: f(drug), [pubchem_synonyms, chembl_match], deadline_s=deadline_s)
    pubchem = pubchem or []
    out, seen = [{"name": drug, "source": "the name you typed", "tick": True}], {drug.lower()}

    def add(name, source, tick):
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append({"name": name, "source": source, "tick": tick})

    for name, kind in (chembl or {}).get("synonyms") or []:
        kind = str(kind or "OTHER").upper()
        if kind not in _CHEMBL_USED:
            continue
        name = str(name).strip()
        cleaned = name if kind == "RESEARCH_CODE" and 3 <= len(name) <= 20 else clean_synonym(name)
        add(cleaned, "ChEMBL " + kind.lower().replace("_", " "), kind in _CHEMBL_DEFAULT_TICK)
    first_pubchem = 0
    for s in pubchem:
        c = clean_synonym(s)
        if c and c.lower() not in seen:
            first_pubchem += 1
            add(c, "PubChem", not chembl and first_pubchem <= 3)    # no ChEMBL entry: tick PubChem's first names
    return {"names": out, "pubchem_found": bool(pubchem), "chembl": chembl, "pubchem_count": len(pubchem)}
