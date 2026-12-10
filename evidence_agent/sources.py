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


MAX_SEARCH_NAMES = 30          # more names than this make Europe PMC queries too long and slow (or rejected)


def search_names(names, limit=MAX_SEARCH_NAMES, max_chars=1500):
    """The names a query actually uses: duplicates (any case) and very long names dropped, at most `limit` names and
    about max_chars characters, in the order given (the client's first choices first)."""
    out, seen, size = [], set(), 0
    for n in names:
        n = " ".join(str(n).replace('"', " ").split())
        if not n or len(n) > 80 or n.lower() in seen:
            continue
        if len(out) >= limit or size + len(n) + 6 > max_chars:
            break
        out.append(n); seen.add(n.lower()); size += len(n) + 6
    return out


def names_query(names):
    """An OR-list of the names, quoted. Never longer than search_names allows, whatever the client ticked."""
    return " OR ".join(f'"{n}"' for n in search_names(names))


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
            "emails": author_emails(x), "open_access": x.get("isOpenAccess") == "Y",
            "has_pdf": x.get("hasPDF") == "Y", "in_epmc": x.get("inEPMC") == "Y"}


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


def epmc_search(query, from_year=None, to_year=None, page_size=25, timeout=45):
    """Records matching a Europe PMC query (core results, with abstracts and language). [] if Europe PMC fails."""
    q = f"({query})" + (f" AND PUB_YEAR:[{int(from_year)} TO {int(to_year)}]" if from_year else "")
    data = net.get_json(f"{EPMC}/search", {"query": q, "format": "json", "resultType": "core",
                                          "pageSize": page_size}, timeout=timeout)
    if not data:
        return [], None
    return [rec_from_epmc(x) for x in data.get("resultList", {}).get("result", [])], data.get("hitCount")


def epmc_count(query, timeout=30):
    """Number of Europe PMC records for a query (None if Europe PMC didn't answer)."""
    data = net.get_json(f"{EPMC}/search", {"query": query, "format": "json", "resultType": "lite", "pageSize": 1},
                        timeout=timeout)
    try:
        return int(data.get("hitCount", 0)) if data else None
    except (TypeError, ValueError):
        return None


def epmc_references(record_id, timeout=30):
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


def pubmed_abstracts(pmids, timeout=30):
    """Abstracts straight from PubMed (NCBI E-utilities, free, no key), up to 200 PMIDs in one request: a second
    source for papers whose Europe PMC record has none. {pmid: abstract}; {} if PubMed doesn't answer."""
    pmids = [str(p) for p in pmids if str(p or "").isdigit()][:200]
    if not pmids:
        return {}
    r = net.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                {"db": "pubmed", "id": ",".join(pmids), "rettype": "abstract", "retmode": "xml"}, timeout=timeout)
    if r is None:
        return {}
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return {}
    out = {}
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        parts = [clean("".join(a.itertext())) for a in art.iter("AbstractText")]
        text = " ".join(p for p in parts if p)
        if pmid and len(text) > 40:
            out[pmid] = text
    return out


def _xml_paragraphs(raw):
    """Paragraphs of a JATS article. Tolerates a DOCTYPE and named entities (&nbsp; etc.) that ElementTree can't
    resolve; falls back to a plain <p> scan if the XML still won't parse."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    text = re.sub(r"<!DOCTYPE[^>]*(\[[^\]]*\])?>", "", text, count=1)
    text = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)\w+;", " ", text)
    try:
        root = ET.fromstring(text.encode("utf-8"))
        body = root.find(".//body")
        paras = [clean("".join(p.itertext())) for p in (body if body is not None else root).iter("p")]
    except ET.ParseError:
        paras = [clean(p) for p in re.findall(r"<p[\s>].*?</p>", text, flags=re.S)]
    return [p for p in paras if p]


def epmc_fulltext_paragraphs(pmcid, timeout=40):
    r = net.get(f"{EPMC}/{pmcid}/fullTextXML", timeout=timeout)
    return _xml_paragraphs(r.content) if r is not None else []


def bioc_paragraphs(pmcid, timeout=40):
    """NCBI's BioC service for the PMC open-access subset: the same full text in another format, from another host."""
    data = net.get_json(f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode",
                        timeout=timeout, tries=2)
    out = []
    for coll in (data if isinstance(data, list) else [data] if isinstance(data, dict) else []):
        for doc in (coll or {}).get("documents") or []:
            for ps in doc.get("passages") or []:
                kind = str((ps.get("infons") or {}).get("section_type", "")).upper()
                if kind not in ("REF", "TITLE", "FIG", "TABLE", "COMP_INT", "AUTH_CONT", "ACK_FUND") and len(ps.get("text") or "") > 80:
                    out.append(clean(ps["text"]))
    return out


# ---------- free legal copies ----------
def find_free_copy(rec, contact_email):
    """Europe PMC first, then Unpaywall. Never unofficial sources. Unpaywall is skipped (and says so) when no
    CONTACT_EMAIL is set, because its terms ask callers for one."""
    if rec.get("pmcid"):
        return {"available": True, "route": "Europe PMC", "url": f"https://europepmc.org/article/PMC/{rec['pmcid']}",
                "pdf_url": None, "pmcid": rec["pmcid"]}
    if not rec.get("doi"):
        return {"available": False, "route": None, "url": None, "pdf_url": None, "note": "no PMCID or DOI"}
    if not contact_email or "example" in contact_email:
        return {"available": False, "route": None, "url": None, "pdf_url": None,
                "note": "Unpaywall not asked: set CONTACT_EMAIL in the secrets"}
    data = net.get_json(f"https://api.unpaywall.org/v2/{urllib.parse.quote(rec['doi'])}", {"email": contact_email},
                        timeout=20)
    loc = (data or {}).get("best_oa_location") or {}
    if loc.get("url"):
        m = re.search(r"PMC\d+", loc.get("url") or "")
        return {"available": True, "route": "Unpaywall", "url": loc["url"], "pdf_url": loc.get("url_for_pdf"),
                "pmcid": m.group(0) if m else None}
    return {"available": False, "route": None, "url": None, "pdf_url": None,
            "note": "no open-access copy known to Unpaywall" if data else "Unpaywall did not answer"}


def full_text(rec, contact_email):
    """Paragraphs of a free legal full text, trying each route in turn: Europe PMC XML, NCBI BioC, the Europe PMC
    PDF, then an open-access PDF found by Unpaywall. Returns (paragraphs, route, note) - the note says what was
    tried when nothing worked, for the run report."""
    res = find_free_copy(rec, contact_email)
    tried = []
    pmcid = res.get("pmcid")
    if pmcid:
        paras = epmc_fulltext_paragraphs(pmcid)
        if paras:
            return paras, "Europe PMC full text", None
        tried.append("Europe PMC XML")
        paras = bioc_paragraphs(pmcid)
        if paras:
            return paras, "PMC open access (NCBI BioC)", None
        tried.append("NCBI BioC")
        data = download_pdf(f"https://europepmc.org/articles/{pmcid}?pdf=render")
        paras = pdf_chunks(pdf_text(data)) if data else []
        if paras:
            return paras, "Europe PMC PDF", None
        tried.append("Europe PMC PDF")
    if res.get("pdf_url"):
        data = download_pdf(res["pdf_url"])
        paras = pdf_chunks(pdf_text(data)) if data else []
        if paras:
            return paras, "open-access PDF (Unpaywall)", None
        tried.append("Unpaywall PDF (blocked or not a PDF)")
    note = res.get("note") or ("no text from: " + ", ".join(tried) if tried else "no free copy found")
    return [], res.get("route"), note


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
def pubchem_synonyms(drug, timeout=12, max_records=4):
    """Synonyms of every PubChem record the name matches (a drug's name often matches both its free form and its
    salt), plus the parent compound's, merged in order. A medicine sold as a salt is often listed under the free
    form with its common names marked '(Salt/Mix)'; names.clean_synonym strips that mark."""
    q = urllib.parse.quote(drug)
    data, parent = net.parallel(lambda u: net.get_json(u, timeout=timeout), [
        f"{PUBCHEM}/compound/name/{q}/synonyms/JSON", f"{PUBCHEM}/compound/name/{q}/cids/JSON?cids_type=parent"],
        deadline_s=timeout * 2)
    out, cids = [], set()
    try:
        for info in (data or {}).get("InformationList", {}).get("Information", [])[:max_records]:
            cids.add(info.get("CID"))
            out += [x for x in info.get("Synonym", []) if x not in out]
    except (TypeError, AttributeError):
        pass
    pcids = [c for c in ((parent or {}).get("IdentifierList") or {}).get("CID", []) if c not in cids][:1]
    if pcids:
        extra = net.get_json(f"{PUBCHEM}/compound/cid/{pcids[0]}/synonyms/JSON", timeout=timeout)
        try:
            for info in extra["InformationList"]["Information"]:
                out += [x for x in info.get("Synonym", []) if x not in out]
        except (TypeError, KeyError):
            pass
    return out


def pubchem_structure(drug, timeout=12):
    """Does PubChem resolve the name to a defined compound with a structure? PubChem keeps defined compounds (each
    with a structure, InChIKey and formula) apart from substance records (what depositors sent, which include
    mixtures, extracts and foods). Returns {"status": "ok"|"no"|"failed", "cids", "title", "formula", "inchikey",
    "substance": "ok"|"no"|"failed", "n_substances"}."""
    q = urllib.parse.quote(drug)
    got = net.parallel(lambda u: net.lookup_json(u, timeout=timeout), [
        f"{PUBCHEM}/compound/name/{q}/property/Title,MolecularFormula,InChIKey/JSON",
        f"{PUBCHEM}/substance/name/{q}/sids/JSON"], deadline_s=timeout * 2)
    (cs, cdata), (ss_, sdata) = [g or ("failed", None) for g in got]
    props = [p for p in ((cdata or {}).get("PropertyTable") or {}).get("Properties", []) if p.get("InChIKey")]
    sids = []
    for info in ((sdata or {}).get("InformationList") or {}).get("Information", []):
        sids += info.get("SID", [])
    out = {"status": "ok" if props else ("no" if cs in ("ok", "no") else "failed"),
           "cids": [p.get("CID") for p in props], "substance": ss_ or "failed", "n_substances": len(sids)}
    if props:
        out.update(title=props[0].get("Title"), formula=props[0].get("MolecularFormula"), inchikey=props[0]["InChIKey"])
    return out


def chembl_match(drug, timeout=15):
    """ChEMBL molecule whose preferred name or a synonym is the drug, with its synonyms and their types.
    {} if ChEMBL answered with no match, None if it didn't answer."""
    data = net.get_json(f"{CHEMBL}/molecule/search.json", {"q": drug, "limit": 10}, timeout=timeout)
    if data is None:
        return None
    want = drug.strip().lower()
    mols = data.get("molecules") or []
    family = lambda m: ((m.get("molecule_hierarchy") or {}).get("parent_chembl_id") or m.get("molecule_chembl_id"))
    for m in mols:
        syns = m.get("molecule_synonyms") or []
        names = [(m.get("pref_name") or "").lower()] + [(x.get("molecule_synonym") or "").lower() for x in syns]
        if want in names:
            # the parent compound and its salt forms are one medicine: merge their names (salt names flagged)
            fam = family(m)
            out, seen = [], set()
            for mm in [m] + [x for x in mols if x is not m and family(x) == fam]:
                salt = mm is not m and mm.get("molecule_chembl_id") != fam
                for x in mm.get("molecule_synonyms") or []:
                    n = x.get("molecule_synonym")
                    if n and n.lower() not in seen:
                        seen.add(n.lower())
                        out.append([n, x.get("syn_type"), "salt form" if salt else ""])
            return {"chembl_id": m.get("molecule_chembl_id"), "parent_id": fam, "max_phase": m.get("max_phase"),
                    "type": m.get("molecule_type"), "structure_type": m.get("structure_type"), "name": m.get("pref_name"), "synonyms": out}
    return {}
