"""Free scholarly sources, no login: Europe PMC (search, reference lists, open-access full text), Unpaywall (free legal
copies), PubChem and ChEMBL (names). Every call has a short timeout; nothing here is specific to any drug."""
import io
import re
import hashlib
import difflib
import datetime
import urllib.parse
import xml.etree.ElementTree as ET

from . import net
from .text import clean, sentences

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
YEAR_NOW = datetime.date.today().year


def names_query(names):
    return " OR ".join(f'"{n}"' for n in names)


# ---------- Europe PMC ----------
def rec_from_epmc(x):
    ji = x.get("journalInfo") or {}
    j = ji.get("journal") or {}
    return {"id": f'{x.get("source")}:{x.get("id")}', "title": clean(x.get("title")),
            "year": str(x.get("pubYear") or ""), "authors": x.get("authorString", ""),
            "journal": clean(j.get("title", "") or x.get("journalTitle", "")),
            "journal_abbrev": j.get("isoabbreviation") or j.get("medlineAbbreviation", ""),
            "issn": j.get("issn") or j.get("essn"), "volume": ji.get("volume"), "issue": ji.get("issue"),
            "pages": x.get("pageInfo"), "pmid": x.get("pmid"), "doi": x.get("doi"), "pmcid": x.get("pmcid"),
            "abstract": clean(x.get("abstractText")), "language": (x.get("language") or "eng").lower(),
            "cited_by": x.get("citedByCount", 0), "pub_types": ((x.get("pubTypeList") or {}).get("pubType") or []),
            "emails": author_emails(x)}


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def author_emails(x):
    """Author e-mail addresses printed in the record's affiliations (the corresponding author's, usually), with the
    author's name: [{"name", "email"}], at most 3. Europe PMC core results carry them for many recent papers."""
    out = []
    for a in ((x.get("authorList") or {}).get("author") or []):
        texts = [a.get("affiliation") or ""] + [d.get("affiliation") or "" for d in
                                                ((a.get("authorAffiliationDetailsList") or {}).get("authorAffiliation") or [])]
        for m in _EMAIL.findall(" ".join(texts)):
            m = m.rstrip(".")
            if m not in [o["email"] for o in out]:
                out.append({"name": a.get("fullName") or a.get("lastName") or "", "email": m})
    return out[:3]


def epmc_search(query, from_year=None, to_year=None, page_size=25, timeout=20):
    """Records matching a Europe PMC query (core results, with abstracts and language). [] if Europe PMC fails."""
    q = f"({query})" + (f" AND PUB_YEAR:[{int(from_year)} TO {int(to_year)}]" if from_year else "")
    data = net.get_json(f"{EPMC}/search", {"query": q, "format": "json", "resultType": "core",
                                          "pageSize": page_size}, timeout=timeout)
    if not data:
        return [], None
    return [rec_from_epmc(x) for x in data.get("resultList", {}).get("result", [])], data.get("hitCount")


def epmc_count(query, timeout=12):
    """Number of Europe PMC records for a query (None if Europe PMC didn't answer)."""
    data = net.get_json(f"{EPMC}/search", {"query": query, "format": "json", "resultType": "lite", "pageSize": 1},
                        timeout=timeout)
    try:
        return int(data.get("hitCount", 0)) if data else None
    except (TypeError, ValueError):
        return None


def epmc_references(record_id, timeout=20):
    """The papers a record cites (citation chasing). Works best on reviews."""
    if ":" not in record_id:
        return []
    src, ext = record_id.split(":", 1)
    data = net.get_json(f"{EPMC}/{src}/{ext}/references", {"format": "json", "pageSize": 100}, timeout=timeout)
    out = []
    for x in (data or {}).get("referenceList", {}).get("reference", []):
        title = clean(x.get("title"))
        if not title:
            continue
        rid = f'{x["source"]}:{x["id"]}' if x.get("id") and x.get("source") else \
            "REF:" + hashlib.sha1(title.lower().encode()).hexdigest()[:10]
        out.append({"id": rid, "title": title, "year": str(x.get("pubYear") or ""), "authors": x.get("authorString", ""),
                    "journal": x.get("journalAbbreviation", ""), "doi": x.get("doi"), "pmcid": None, "abstract": "",
                    "language": "eng"})
    return out


def epmc_enrich(rec):
    """Fill in abstract, language and identifiers for a paper seen only in a reference list. True if an abstract was added."""
    src, ext = rec["id"].split(":", 1)
    if src in ("MED", "PMC", "AGR", "CBA", "CTX", "ETH", "HIR", "PAT", "PPR"):
        q = f"EXT_ID:{ext} AND SRC:{src}"
    elif rec.get("doi"):
        q = f'DOI:"{rec["doi"]}"'
    else:
        q = f'TITLE:"{rec["title"][:150]}"'
    hits, _ = epmc_search(q, page_size=1, timeout=12)
    if not hits:
        return False
    full = hits[0]
    if difflib.SequenceMatcher(None, rec["title"].lower(), full["title"].lower()).ratio() < 0.9:
        return False                                    # safeguard: don't merge another paper's abstract
    for k, v in full.items():
        if v and (not rec.get(k) or (k == "language" and rec.get(k) == "eng")):
            rec[k] = v
    return bool(rec.get("abstract"))


def epmc_fulltext_paragraphs(pmcid, timeout=25):
    r = net.get(f"{EPMC}/{pmcid}/fullTextXML", timeout=timeout)
    if not r:
        return []
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return []
    body = root.find(".//body")
    return [clean("".join(p.itertext())) for p in (body if body is not None else root).iter("p")]


# ---------- free legal copies ----------
def find_free_copy(rec, contact_email):
    """Europe PMC open access first, then Unpaywall. Never unofficial sources."""
    if rec.get("pmcid"):
        return {"available": True, "route": "Europe PMC open access", "url": f"https://europepmc.org/article/PMC/{rec['pmcid']}",
                "pdf_url": None}
    if rec.get("doi") and contact_email and "example" not in contact_email:
        data = net.get_json(f"https://api.unpaywall.org/v2/{urllib.parse.quote(rec['doi'])}", {"email": contact_email},
                            timeout=15)
        loc = (data or {}).get("best_oa_location") or {}
        if loc.get("url"):
            return {"available": True, "route": "Unpaywall", "url": loc["url"], "pdf_url": loc.get("url_for_pdf")}
    return {"available": False, "route": None, "url": None, "pdf_url": None}


def download_pdf(url, timeout=30):
    r = net.get(url, timeout=timeout, tries=1)
    data = r.content if r is not None and len(r.content) < 30_000_000 else b""
    return data if data.startswith(b"%PDF") else None


def pdf_text(data, max_pages=20):
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages[:max_pages])
    except Exception:
        return ""


def pdf_chunks(text):
    """Paragraph-sized chunks of PDF text (PDFs often lack blank lines between paragraphs)."""
    text = re.sub(r"-\n(?=[a-z])", "", text)
    chunks = [clean(c) for c in re.split(r"\n\s*\n|(?<=\.)\n(?=[A-Z])", text)]
    if len(chunks) < 5:
        chunks, cur = [], ""
        for s in sentences(text):
            cur += " " + s
            if len(cur) > 700:
                chunks.append(cur.strip()); cur = ""
        chunks.append(cur.strip())
    return [c for c in chunks if c]


def pick_passages(paras, names, keywords, max_chars=3500):
    """Keep the paragraphs most about the questions (keywords) and the drug (names), up to max_chars, in order."""
    kws = [k.lower() for k in keywords]
    nms = [n.lower() for n in names]
    scored = []
    for i, p in enumerate(paras):
        low = p.lower()
        score = sum(k in low for k in kws) + 2 * any(n in low for n in nms)
        if len(p) > 80:
            scored.append((score, i, p))
    keep, total = [], 0
    for score, i, p in sorted(scored, key=lambda x: (-x[0], x[1])):
        if total + len(p) > max_chars:
            continue
        keep.append((i, p)); total += len(p)
    return "\n\n".join(p for i, p in sorted(keep))


# ---------- names: PubChem and ChEMBL ----------
def pubchem_synonyms(drug, timeout=12):
    data = net.get_json(f"{PUBCHEM}/compound/name/{urllib.parse.quote(drug)}/synonyms/JSON", timeout=timeout)
    try:
        info = data["InformationList"]["Information"]
        return list(info[0].get("Synonym", [])) if info else []
    except (TypeError, KeyError, IndexError):
        return []


def chembl_match(drug, timeout=15):
    """ChEMBL molecule whose preferred name or a synonym is the drug, with its synonyms and their types.
    {} if ChEMBL answered with no match, None if it didn't answer."""
    data = net.get_json(f"{CHEMBL}/molecule/search.json", {"q": drug, "limit": 10}, timeout=timeout)
    if data is None:
        return None
    want = drug.strip().lower()
    for m in data.get("molecules") or []:
        syns = m.get("molecule_synonyms") or []
        names = [(m.get("pref_name") or "").lower()] + [(x.get("molecule_synonym") or "").lower() for x in syns]
        if want in names:
            return {"chembl_id": m.get("molecule_chembl_id"), "max_phase": m.get("max_phase"),
                    "type": m.get("molecule_type"), "name": m.get("pref_name"),
                    "synonyms": [[x.get("molecule_synonym"), x.get("syn_type")] for x in syns if x.get("molecule_synonym")]}
    return {}
