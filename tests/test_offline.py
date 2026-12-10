"""Offline tests: every network call and every model call is mocked, so these run anywhere in a few seconds.
Run: python tests/test_offline.py   (or pytest tests/)
The compound is made up ("Testamide"), so the tests can't lean on any real drug's data."""
import os
import re
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evidence_agent as EA
from evidence_agent import net, text as T
from evidence_agent.pipeline import Run
from evidence_agent.sources import YEAR_NOW as T_YEAR

DRUG = "Testamide"
LANG_COUNTS = {"eng": 900, "ger": 40, "deu": 5, "jpn": 25, "fre": 12}


def record(i, year, lang, title, abstract, **kw):
    return {"source": "MED", "id": str(i), "pubYear": year, "language": lang, "title": title, "abstractText": abstract,
            "authorString": "Doe J.", "citedByCount": kw.get("cited", 0),
            "pubTypeList": {"pubType": kw.get("types", ["Journal Article"])}, "pmid": str(i), "doi": f"10.1/{i}",
            "pageInfo": "101-9", "journalInfo": {"volume": "12", "issue": "3", "journal": {"title": "J Test", "issn": "1234-5678"}},
            "authorList": {"author": [{"fullName": "Doe J", "authorAffiliationDetailsList": {"authorAffiliation": [
                {"affiliation": "Dept of Tests, Example University. j.doe@example.org."}]}}]} if kw.get("email") else {}}


PAPERS = [
    record(1, 1968, "ger", "[Testamide bei Gallenwegserkrankungen]", "Testamide wurde 40 Patienten gegeben."),
    record(2, 1975, "fre", "[Le testamide chez l'homme]", "Etude clinique du testamide."),
    record(3, 1983, "jpn", "[Clinical study of testamide]", "Testamide was given to patients."),
    record(4, 1990, "eng", "Testamide in 60 patients: a randomised controlled trial",
           "Sixty patients received testamide 0.4 g three times a day for 7 days. Mild nausea was reported in 4 patients. "
           "No patient stopped treatment."),
    record(5, 2001, "eng", "Pharmacokinetics of testamide in healthy volunteers",
           "Twelve healthy volunteers received 500 µg twice daily. Plasma levels peaked at 2 hours."),
    record(6, 2015, "eng", "Testamide: a review of current evidence",
           "We summarise the evidence. A previous trial reported that testamide was well tolerated at 1200 mg daily [16].",
           types=["Review"], cited=50),
    record(7, 2019, "eng", "Testamide as a fluorogenic assay substrate for enzyme activity",
           "Testamide substrate fluorescence assay in vitro."),
    record(8, 2023, "eng", "Testamide for a new indication: phase II trial",
           "Forty adults received testamide 1200 mg per day. Headache was the most common adverse event.", email=True),
    record(9, 1979, "kor", "[Testamide in Korea]", "Korean study."),        # a language the client won't choose
    record(11, 2005, "eng", "Testamide dosing in rats", "Rats received testamide 25 mg/kg daily for four weeks."),
    record(10, 1972, "deu", "[Testamide in der Praxis]", "Testamide bei 20 Patienten."),   # German under its other code
]


# Made-up registry entries, one per kind of case the scope guard must handle
STRUCTURES = {DRUG.lower(): ("Testamide", "C10H9NO2", "AAAAAAAAAAAAAA-UHFFFAOYSA-N"),
              "testarin": ("Testarin", "C21H20O6", "BBBBBBBBBBBBBB-UHFFFAOYSA-N")}
SUBSTANCES_ONLY = {"testaroot"}                       # an extract: substance records, no defined compound
CHEMBL_ONLY = {"testabody": {"pref_name": "TESTABODY", "molecule_chembl_id": "CHEMBL9", "molecule_type": "Antibody",
                             "structure_type": "SEQ", "molecule_synonyms": [{"molecule_synonym": "Testabody", "syn_type": "INN"}]},
               "testablend": {"pref_name": "TESTABLEND", "molecule_chembl_id": "CHEMBL8", "molecule_type": "Unknown",
                              "structure_type": "NONE", "molecule_synonyms": [{"molecule_synonym": "Testablend", "syn_type": "OTHER"}]}}
UNREACHABLE = {"testaflaky"}


def fake_lookup_json(url, params=None, timeout=15, tries=2):
    import urllib.parse as up
    m = re.search(r"/(compound|substance)/name/([^/]+)/", url)
    if not m:
        data = fake_get_json(url, params, timeout, tries)
        return ("ok", data) if data is not None else ("no", None)
    name = up.unquote(m.group(2)).lower()
    if name in UNREACHABLE:
        return "failed", None
    if m.group(1) == "compound" and name in STRUCTURES:
        t, f, k = STRUCTURES[name]
        return "ok", {"PropertyTable": {"Properties": [{"CID": 4242, "Title": t, "MolecularFormula": f, "InChIKey": k}]}}
    if m.group(1) == "substance" and (name in SUBSTANCES_ONLY or name in STRUCTURES):
        return "ok", {"InformationList": {"Information": [{"SID": [101, 102, 103]}]}}
    return "no", None


def fake_get_json(url, params=None, timeout=15, tries=2):
    q = (params or {}).get("query", "")
    if "pubchem" in url:
        if DRUG.lower() not in url.lower():
            return None
        return {"InformationList": {"Information": [{"Synonym": [DRUG, "Testamidum [INN-Latin]", "Testamid", "12345-67-8",
                "NSC 99999", "TESTAMIDE SODIUM", "Testamide standard solution", "テスタミド", "UNII-ABC123XYZ",
                "TESTAMID", "Pilot 12;", "4METHYL2HTESTAMIDE2ONE", "4-Methyl-2H-testamid-2-one", "4METHYL2HTESTAMID2ONE",
                "2H-Testamid-2-one, 4-methyl-", "Testamide, Gallofix"]}]}}
    if "chembl" in url:
        want = str((params or {}).get("q", "")).lower()
        if want in UNREACHABLE:
            return None
        if want in CHEMBL_ONLY:
            return {"molecules": [CHEMBL_ONLY[want]]}
        if DRUG.lower() not in str(params).lower():
            return {"molecules": []}
        return {"molecules": [{"pref_name": "TESTAMIDE", "molecule_chembl_id": "CHEMBL0", "max_phase": 4,
                "molecule_synonyms": [{"molecule_synonym": "Testamide", "syn_type": "INN"},
                                      {"molecule_synonym": "Gallofix", "syn_type": "TRADE_NAME"},
                                      {"molecule_synonym": "TX-101", "syn_type": "RESEARCH_CODE"}]}]}
    if url.endswith("/references"):
        return {"referenceList": {"reference": [{"source": "MED", "id": "1", "title": "[Testamide bei Gallenwegserkrankungen]", "pubYear": 1968},
                                                {"title": "Testamide in rats", "pubYear": 1960}]}}
    if not url.endswith("/search"):
        return None
    if params.get("resultType") == "lite":                       # counts
        m = re.search(r"AND \(?((?:LANG:\w+(?: OR )?)+)\)?$", q)
        if m:
            return {"hitCount": sum(LANG_COUNTS.get(c, 0) for c in re.findall(r"LANG:(\w+)", m.group(1)))}
        m = re.search(r"PUB_YEAR:\[(\d+) TO (\d+)\]", q)
        if m:
            lo = int(m.group(1))
            return {"hitCount": 0 if lo < 1960 else (lo - 1950)}
        return {"hitCount": 5}
    res = PAPERS
    if "NOT LANG:eng" in q:
        res = [p for p in PAPERS if p["language"] != "eng"]
    m = re.search(r"LANG:(\w+)\)?$", q.split("PUB_YEAR")[0].strip().rstrip(")").strip())
    langs = re.findall(r"LANG:(\w+)", q)
    if langs and "NOT LANG" not in q:
        res = [p for p in res if p["language"] in langs]
    m = re.search(r"PUB_YEAR:\[(\d+) TO (\d+)\]", q)
    if m:
        res = [p for p in res if int(m.group(1)) <= p["pubYear"] <= int(m.group(2))]
    if "EXT_ID:" in q:
        ext = re.search(r"EXT_ID:(\S+)", q).group(1)
        res = [p for p in PAPERS if p["id"] == ext]
    return {"hitCount": len(res), "resultList": {"result": res}}


net.get_json = fake_get_json
net.lookup_json = fake_lookup_json
net.get = lambda *a, **k: None                                  # no full texts or PDFs offline


class FakeLLM:
    """Answers each small task the way a well-behaved model would, keyed by the request label."""
    def __init__(self):
        self.calls, self.current, self.mode = [], "fake-model", "dev"

    def json(self, prompt, label="", agent="", max_seconds=0):
        self.calls.append({"label": label, "agent": agent, "model": "fake-model", "ok": True})
        if label == "scope: constituents":
            return {"constituents": ["Testarin", "Testarol"]}
        if label == "scope: questions":
            qs = re.findall(r"- (q\d+): (.*)", prompt)
            return {k: {"on_topic": "racing" not in t.lower(), "why": "test", "search_terms": ["adverse", "dose"],
                        "keywords": ["adverse", "dose", "nausea", "headache"]} for k, t in qs}
        if label == "scope: interpret question":
            return {"interpretation": "Doses given, as reported", "population": "human and animal", "from_year": 1990,
                    "to_year": None, "study_types": ["not a type"], "outcome": "doses as written plus total mg/day",
                    "assumptions": ["animal doses count"], "ambiguities": ["per kg or total?"]}
        if label == "names: sort":
            out = {}
            for n, name in re.findall(r"(N\d+) \| (.*)", prompt):
                cls = ("junk" if "Pilot" in name or ", Gallofix" in name else "related" if "SODIUM" in name
                       else "chemical" if "-" in name and "TX" not in name else "trade" if name == "Gallofix"
                       else "code" if name == "TX-101" else "foreign" if not name.isascii() else "generic")
                out.setdefault(cls, []).append(n)
            return out
        if label == "scout: fill gaps":
            return [{"terms": "clinical", "name": DRUG, "from_year": 1960, "to_year": 1990, "language": "ger"}]
        if label == "scout: off-target uses":
            return {"off_target_uses": ["fluorogenic assay substrate"], "words": ["substrate", "fluoresc", "testamide", "patients"],
                    "note": "Assay-substrate papers are irrelevant."}
        if label == "triage batch":
            ps = re.findall(r"P(\d+) \| \d+ \| [^|]+ \| ([^|]+)\|", prompt)
            out = []
            for p, title in ps:
                off = "substrate" in title.lower()
                out.append({"p": f"P{p}", "relevant_to": ["q1", "q2"], "priority": "none" if off else "high",
                            "read_deeper": not off, "off_target": off, "why": "test", "gist_en": "gist",
                            "species": "animal" if "rats" in title.lower() else "in vitro" if off else "human"})
            return out
        if label.startswith("read") or label.startswith("investigator: read"):
            prompt = prompt.split("PAPER:", 1)[1].split("Return a JSON list")[0]      # only the paper itself
            if "randomised controlled trial" in prompt:
                return [{"question": "q2", "fact": "Sixty patients received 0.4 g three times a day.", "study_type": "randomised controlled trial",
                         "species": "human", "population": "patients", "n": 60, "route": "oral",
                         "dose_text": "0.4 g three times a day for 7 days", "dose_mg_per_day_min": 2400, "dose_mg_per_day_max": 2400,
                         "first_hand": True, "quote": "Sixty patients received testamide 0.4 g three times a day for 7 days."},
                        {"question": "q1", "fact": "Mild nausea in 4 of 60 patients.", "study_type": "randomised controlled trial",
                         "species": "human", "population": "patients", "n": 60, "first_hand": True,
                         "quote": "Mild nausea was reported in 4 patients."},
                        {"question": "q1", "fact": "Three deaths from liver failure.", "study_type": "randomised controlled trial",
                         "species": "human", "n": 60, "first_hand": True,
                         "quote": "Three patients died of acute hepatic failure within six weeks."}]
            if "review" in prompt.lower():
                return [{"question": "q1", "fact": "Well tolerated at 1200 mg daily.", "study_type": "controlled clinical trial",
                         "species": "human", "n": 40, "first_hand": True,
                         "quote": "A previous trial reported that testamide was well tolerated at 1200 mg daily [16]."}]
            if "in rats" in prompt:
                return [{"question": "q2", "fact": "Rats received 25 mg/kg daily.", "study_type": "animal study", "species": "animal",
                         "n": None, "dose_text": "25 mg/kg daily", "first_hand": True,
                         "quote": "Rats received testamide 25 mg/kg daily for four weeks."}]
            if "healthy volunteers" in prompt:
                return [{"question": "q2", "fact": "500 µg twice daily.", "study_type": "pharmacokinetic study", "species": "human",
                         "n": 12, "dose_text": "500 µg twice daily", "dose_mg_per_day_min": 1, "dose_mg_per_day_max": 1,
                         "first_hand": True, "quote": "Twelve healthy volunteers received 500 µg twice daily."}]
            return []
        if label == "sceptic review":
            return [{"f": "F1", "code": "made_up_code", "why": "ignored"}]
        if label.startswith("brief"):
            fs = re.findall(r"(F\d+) \[", prompt)
            return {"answer": "Mild nausea was reported in 4 of 60 patients.", "points": [{"f": f, "sentence": "x"} for f in fs[:2]],
                    "confidence": "high", "caveat": "test"}
        if label == "investigator: plan":
            return {"in_scope": "fries" not in prompt.lower(), "why": "not about the compound", "keywords": ["nausea"]}
        if label == "investigator: answer":
            return {"answerable": True, "answer": "Nausea in 4 patients.", "cites": ["F1"], "missing": ""}
        if label == "investigator: triage":
            return []
        return None


def test_text_checks():
    fx = "0.4 g (2 tablets, 0.2 g each) orally (PO.), 3 times a day (TID.), daily before meals, continuously for 7 days"
    assert T.dose_arithmetic_ok({"dose": fx, "dose_mg_per_day": 2400}) is False      # the 3x vs 6x mistake is caught
    assert T.dose_arithmetic_ok({"dose": fx, "dose_mg_per_day": 1200}) is True
    assert T.dose_arithmetic_ok({"dose": "500 µg twice daily", "dose_mg_per_day": 1.0}) is True
    assert T.dose_arithmetic_ok({"dose": "1000 IU daily", "dose_mg_per_day": 1000}) is None
    assert T.dose_arithmetic_ok({"dose": "10 mg/kg twice daily", "dose_mg_per_day": 1400}) is False
    assert T.dose_arithmetic_ok({"dose": "400 mg every 6 hours", "dose_mg_per_day": 1600}) is True
    assert T.is_second_hand({"title": "An evidence-graded appraisal"}, {"quote": "x"})
    assert T.is_second_hand({"title": "A trial"}, {"quote": "was well tolerated in volunteers [16]"})
    assert not T.is_second_hand({"title": "A trial in 40 adults"}, {"fact": "40 adults took it", "quote": "Forty adults received it."})
    fake = "Three patients receiving X 1200 mg daily died of acute hepatic failure within six weeks."
    assert T.overlap(fake, "Sixty patients received the drug for seven days. Mild nausea was reported.") < 0.7


def test_names():
    found = EA.gather_names(DRUG)
    names = [n["name"] for n in found["names"]]
    assert names[0] == DRUG
    assert "Testamidum" in names and "Gallofix" in names and "TX-101" in names and "テスタミド" in names
    for junk in ("12345-67-8", "NSC 99999", "Testamide standard solution", "UNII-ABC123XYZ"):
        assert junk not in names, junk
    ticked = [n["name"] for n in found["names"] if n["tick"]]
    assert "Gallofix" in ticked and "TX-101" not in ticked
    # layer 1, code: run-together index forms dropped; case and punctuation duplicates merged, readable form kept
    assert "4METHYL2HTESTAMIDE2ONE" not in names and "4METHYL2HTESTAMID2ONE" not in names
    assert "4-Methyl-2H-testamid-2-one" in names and "Testamid" in names and "TESTAMID" not in names
    assert "Pilot 12" in names                      # code can't tell a depositor label from a name: the model does
    # layer 2, one model request sorts them; junk is unticked (the client can still restore it)
    llm = FakeLLM()
    EA.classify_names(llm, DRUG, found["names"])
    assert [c["label"] for c in llm.calls] == ["names: sort"]
    by = {n["name"]: n for n in found["names"]}
    assert by["Pilot 12"]["cls"] == "junk" and not by["Pilot 12"]["tick"]
    assert by["Testamide, Gallofix"]["cls"] == "junk"
    assert by["Gallofix"]["cls"] == "trade" and by["Gallofix"]["tick"] and by[DRUG]["cls"] == "typed"
    assert by["TESTAMIDE SODIUM"]["cls"] == "related" and not by["TESTAMIDE SODIUM"]["tick"]
    chem = [n for n in found["names"] if n["cls"] == "chemical"]
    assert len(chem) == 2 and sum(n["representative"] for n in chem) == 1
    # no model answer: code guesses, nothing is lost
    found2 = EA.gather_names(DRUG)
    EA.classify_names(None, DRUG, found2["names"])
    assert all(n["cls_by"] in ("code", "you", "ChEMBL") for n in found2["names"]) and len(found2["names"]) == len(names)


def test_time_windows():
    assert T.time_window("What doses were given over the last 50 years?", 2026)[:2] == [1976, 2026]
    assert T.time_window("adverse events in the past two decades", 2026)[:2] == [2006, 2026]
    assert T.time_window("between 1960 and 1980", 2026)[:2] == [1960, 1980]
    assert T.time_window("in the 1970s", 2026)[:2] == [1970, 1979]
    assert T.time_window("since 1990", 2026)[:2] == [1990, 2026]
    assert T.time_window("What doses were given to 2000 patients?", 2026) is None
    assert T.time_window("before 2000 mg was given", 2026) is None
    assert T.time_window("What adverse events have been reported?", 2026) is None


def test_languages_and_eras():
    langs = EA.detect_languages([DRUG, "Gallofix"])
    assert [l["name"] for l in langs] == sorted(l["name"] for l in langs)       # alphabetical
    assert {l["code"] for l in langs} >= {"eng", "deu", "jpn", "fra"}
    german = [l for l in langs if l["name"] == "German"]
    assert len(german) == 1 and german[0]["records"] == 45            # 'ger' and 'deu' merged into one row
    eras, decades = EA.literature_eras([DRUG])
    assert decades[0][0] == 1960 and eras[0][0] == 1800 and eras[-1][1] == 2100


def test_scope():
    llm = FakeLLM()
    from evidence_agent.sources import pubchem_structure, chembl_match
    check = lambda name: EA.check_compound(llm, name, pubchem_structure(name), chembl_match(name))
    sc = check(DRUG)                                  # a defined compound in PubChem: passes, no model call
    assert sc["drug_ok"] is True and sc["refusal"] is None and "CID 4242" in sc["why"] and not llm.calls
    assert sc["rule"] == EA.COMPOUND_RULE and "Defined substances only" in sc["rule"]
    sc = check("french fries")                        # in neither database: refused, told to check the spelling
    assert sc["drug_ok"] is False and sc["reason"] == "not found" and "spelling" in sc["refusal"]


def test_defined_substance_rule():
    """Every kind of case, with mocked PubChem and ChEMBL answers. No allow or deny lists, no model 'is it a drug'."""
    from evidence_agent.sources import pubchem_structure, chembl_match
    llm = FakeLLM()
    check = lambda name: EA.check_compound(llm, name, pubchem_structure(name), chembl_match(name))
    bio = check("Testabody")                          # a biologic: not in PubChem as a compound, ChEMBL antibody
    assert bio["drug_ok"] is True and "antibody" in bio["why"] and not llm.calls
    ext = check("Testaroot")                          # an extract: PubChem substance records only
    assert ext["drug_ok"] is False and ext["reason"] == "mixture" and "substance record" in ext["why"]
    assert ext["suggestions"] == ["Testarin", "Testarol"] and "Testarin" in ext["refusal"]   # model only words it
    assert [c["label"] for c in llm.calls] == ["scope: constituents"]
    con = check("Testarin")                           # its defined constituent passes
    assert con["drug_ok"] is True and con["refusal"] is None
    mix = check("Testablend")                         # ChEMBL lists it, but with no defined molecule type
    assert mix["drug_ok"] is False and mix["reason"] == "mixture" and "not as a defined molecule" in mix["why"]
    gone = check("Zzqxamide")                         # in neither database
    assert gone["drug_ok"] is False and gone["reason"] == "not found"
    down = check("Testaflaky")                        # the databases didn't answer: not refused as 'not a drug'
    assert down["drug_ok"] is None and down["reason"] == "unreachable" and "Try again" in down["refusal"]
    assert EA.check_compound(None, "Testaroot", pubchem_structure("Testaroot"), {})["refusal"]   # works with no model
    import inspect                                    # the old model "is it a drug?" pass route is gone
    assert "scope: compound" not in inspect.getsource(EA.check_compound)
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What adverse events were reported?", "Who won the racing championship?"])
    assert qs[0]["on_topic"] and not qs[1]["on_topic"]


def run_pipeline():
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What adverse events have been reported?", "What doses have been given?"])
    out = tempfile.mkdtemp()
    run = Run(DRUG, [DRUG, "Gallofix"], ["eng", "fre", "ger", "jpn"], qs, "dev", {"why": "test"}, out_dir=out, llm=llm)
    run.run_all()
    return run


def test_pipeline():
    run = run_pipeline()
    S, summ = run.state, run.summary()
    assert not run.meta["errors"], run.meta["errors"]
    assert "MED:9" not in S["records"]                                   # Korean wasn't chosen
    assert summ["non_english_before_1995"] == 4                       # includes the 'deu' paper: one German
    assert S["records"]["MED:10"]["language"] == "deu" and S["records"]["MED:1"]["language"] == "deu"
    assert len(S["triage"]) == sum(run.names_drug(r) for r in S["records"].values())   # no cap: every paper triaged
    assert S["triage"]["MED:7"]["off_target"] and not S["triage"]["MED:7"]["read_deeper"]
    assert "substrate" in run.meta["off_target"]["words"] and "testamide" not in run.meta["off_target"]["words"]
    assert all(not run.may_read(S["records"][i]) for i in ("MED:1", "MED:2", "MED:3"))
    assert "MED:1" not in S["read"] and len(S["translation_queue"]) == 4
    worth = [i for i in run.to_read_list() if run.may_read(S["records"][i]) and run.source_text(S["records"][i])]
    assert set(worth) <= set(S["read"])                                # no cap: every relevant paper read
    L = S["ledger"]
    dose = next(f for f in L.values() if f.get("dose", "") and "0.4 g" in f["dose"])
    assert dose["status"] == "challenged" and dose["mgday_ok"] is False
    assert next(f for f in L.values() if "liver failure" in f["fact"])["status"] == "rejected"
    assert next(f for f in L.values() if "1200 mg daily" in f["fact"])["secondary"]
    assert next(f for f in L.values() if "µg" in (f.get("dose") or ""))["mgday_ok"] is True
    assert run.meta["fake_quote_test"]["rejected"]
    rat = next(f for f in L.values() if "Rats" in f["fact"])
    assert rat["status"] == "verified"                                 # no confirmed scope: people and animals
    # Library: the real routes for each paper; nothing is sent; the client marks what they requested
    assert all(o["status"] == "NEEDED" for o in S["outbox"])
    r = run.routes("MED:8")
    assert r["publisher"] == "https://doi.org/10.1/8" and r["library"] is None
    assert r["author"]["to"] == "j.doe@example.org" and r["author"]["mailto"].startswith("mailto:j.doe@example.org?subject=")
    assert "ISSN: 1234-5678" in r["ill"] and "Pages: 101-9" in r["ill"] and "PMID: 8" in r["ill"]
    run.settings["resolver_url"] = "https://resolver.example.edu/openurl"
    u = run.routes("MED:8")["library"]
    assert u.startswith("https://resolver.example.edu/openurl?url_ver=Z39.88-2004") and "rft_id=info%3Adoi%2F10.1%2F8" in u
    assert "rft.spage=101" in u and "rft.issn=1234-5678" in u
    csv_text = run.ill_csv()
    assert csv_text.splitlines()[0].startswith("Article title,Authors,Journal,ISSN") and len(csv_text.splitlines()) == len(S["outbox"]) + 1
    run.mark_requested("MED:8", "author")
    assert next(o for o in S["outbox"] if o["record"] == "MED:8")["status"] == "REQUESTED via e-mail to the author"
    try:
        run.order_copy("MED:8"); raise AssertionError("order_copy must not do anything yet")
    except NotImplementedError:
        pass
    for a in S["briefing"]["answers"].values():
        assert a["confidence"] in ("moderate", "low")                  # only an abstract-read trial: never "high"
        assert "stud" in a["evidence_size"] and a["thresholds"] == {"human": 20, "animal": 10}
    assert os.path.exists(run.path)
    e = run.ask("How do I cook french fries?")
    assert e["refused"]
    e = run.ask("How do I cook french fries?", force=True)
    assert not e.get("refused")
    again = Run.from_state(json.load(open(run.path)), llm=FakeLLM())
    assert again.summary()["facts"] == summ["facts"]


def test_time_window_run():
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What doses have been given since 2000?"])
    assert qs[0]["window"][:2] == [2000, T_YEAR]
    run = Run(DRUG, [DRUG], ["eng"], qs, "dev", {"why": "test"}, out_dir=tempfile.mkdtemp(), llm=llm)
    run.run_all()
    S = run.state
    assert run.window == [2000, T_YEAR]
    assert all(int(r["year"]) >= 2000 for r in S["records"].values() if "sweep" in r["found_via"][0])
    assert all(int(S["records"][f["paper"]]["year"]) >= 2000 for f in S["ledger"].values())
    assert any("since 2000" in g for g in S["briefing"]["answers"]["q1"]["gaps"])     # 2000s/2010s/2020s gaps flagged


def test_confidence_hierarchy():
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What doses were given to animals?"])
    EA.Planner.confirm(qs[0], population="animal")
    run = Run(DRUG, [DRUG], ["eng"], qs, "dev", {"why": "t"}, out_dir=tempfile.mkdtemp(), llm=llm)
    S = run.state
    for i in (1, 2, 3):
        S["records"][f"P{i}"] = {"id": f"P{i}", "year": "2000", "title": "t", "language": "eng"}
    fact = lambda p, **kw: dict({"paper": p, "question": "q1", "status": "verified", "species": "animal", "secondary": False,
                                 "study_type": "animal study", "controlled": True, "read_from": "full text", "n": 40,
                                 "issues": []}, **kw)
    conf = lambda fs: run.confidence_detail(fs, "q1")
    level, crit = conf([fact("P1")])
    assert level == "high" and {c["name"]: c["status"] for c in crit}["Consistency"] == "unknown"   # one study: unknown
    assert conf([fact("P1", n=12)])[0] == "high"                       # 12 animals meets the animal threshold (10)
    assert conf([fact("P1", n=5)])[0] == "moderate"                    # too small: one level down
    assert conf([fact("P1", n=None)])[0] == "high"                     # size not reported: unknown, not a failure
    assert conf([fact("P1", read_from="abstract only")])[0] == "moderate"
    assert conf([fact("P1", controlled=False), fact("P2", controlled=False)])[0] == "moderate"
    assert conf([fact("P1", controlled=False)])[0] == "low"            # one uncontrolled study
    assert conf([fact("P1", species="human")])[0] == "low"             # people are outside this question's scope
    assert conf([fact("P1", study_type="case report or series", controlled=False),
                 fact("P2", study_type="case report or series", controlled=False)])[0] == "low"
    clash = fact("P2", issues=[("sceptic", "conflicts_with:P1#1: different", "major")])
    assert {c["name"]: c["status"] for c in conf([fact("P1"), fact("P3"), dict(clash, status="challenged")])[1]}["Consistency"] == "unmet"
    EA.Planner.confirm(run.meta["questions"][0], species=["human"])
    assert conf([fact("P1", species="human", n=12)])[0] == "moderate"  # 12 people is below the human threshold (20)
    html = EA.briefing_html({"meta": {"drug": DRUG}, "records": S["records"], "ledger": {}, "history": [],
                             "briefing": {"time": "t", "model": "m", "answers": {"q1": {
                                 "question": "q", "answer": "a", "points": [], "confidence": "high", "fact_ids": [],
                                 "criteria": conf([fact("P1", species="human")])[1]}}}})
    assert "Study design" in html and "✓" in html
    assert EA.pipeline.size_summary([fact("P1", n=40), fact("P2", n=None)]) == "2 studies, 40 participants in total (animals 40); size not reported for 1"


def test_full_text_parsing_and_routes():
    from evidence_agent import sources as SRC
    xml = (b'<?xml version="1.0"?><!DOCTYPE article PUBLIC "-//NLM//DTD JATS" "JATS.dtd"><article><front><p>skip</p></front>'
           b'<body><p>First paragraph&nbsp;with an entity.</p><p>Second <italic>one</italic>.</p></body></article>')
    assert SRC._xml_paragraphs(xml) == ["First paragraph with an entity.", "Second one."]
    assert SRC._xml_paragraphs(b"<article><body><p>Broken & unescaped <p>text</p></body>") != []      # regex fallback
    # routes: Europe PMC XML fails -> NCBI BioC is tried; no CONTACT_EMAIL -> Unpaywall skipped, and said so
    calls = []
    old_get, old_json = net.get, net.get_json
    net.get = lambda url, *a, **k: calls.append(url) or None
    net.get_json = lambda url, *a, **k: calls.append(url) or ([{"documents": [{"passages": [
        {"infons": {"section_type": "RESULTS"}, "text": "Results paragraph that is long enough to be kept by the length filter in the BioC reader, yes indeed."}]}]}]
        if "BioC" in url else None)
    try:
        paras, route, note = SRC.full_text({"pmcid": "PMC1"}, "")
        assert route == "PMC open access (NCBI BioC)" and paras and any("fullTextXML" in c for c in calls)
        paras, route, note = SRC.full_text({"doi": "10.1/x"}, "")
        assert not paras and "CONTACT_EMAIL" in note
    finally:
        net.get, net.get_json = old_get, old_json


def test_topic_query():
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What doses have been given?"])
    qs[0]["search_terms"] = ["testamide dosage", "Gallofix administration", "dose regimen", "clinical dosing"]
    run = Run(DRUG, [DRUG, "Gallofix"], ["eng"], qs, "dev", {"why": "t"}, out_dir=tempfile.mkdtemp(), llm=llm)
    tq = run.topic_query()
    assert "testamide" not in tq.lower() and "gallofix" not in tq.lower()             # names never inside a phrase
    assert "dosage" in tq and "administration" in tq and '"dose regimen"' in tq


def test_today_in_prompts():
    llm = FakeLLM()
    prompts = []
    orig = llm.json
    llm.json = lambda prompt, **kw: (prompts.append(prompt), orig(prompt, **kw))[1]
    EA.interpret_question(llm, DRUG, "What doses were given over the last 10 years?")
    import datetime
    assert datetime.date.today().isoformat() in prompts[0]


def test_question_scope():
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What doses were given over the last 30 years?", "What doses were given?"])
    EA.interpret_questions(llm, DRUG, qs)
    assert qs[0]["scope"]["from_year"] == T_YEAR - 30 and qs[0]["window"][0] == T_YEAR - 30   # code's reading wins
    assert qs[1]["window"][0] == 1990 and qs[1]["scope"]["years_from"] == "model"
    assert qs[1]["scope"]["population"] == "any" and qs[1]["scope"]["study_types"] == []      # not limited: all
    assert set(qs[1]["scope"]["species"]) == {"human", "animal", "in vitro"}
    assert EA.interpret_question(None, DRUG, "What doses were given to patients?")["population"] == "human"
    # the client narrows a question to people: animal facts are out of scope, never challenged
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What adverse events have been reported?", "What doses have been given?"])
    for q in qs:
        EA.apply_scope(q, EA.interpret_question(None, DRUG, q["text"]))
        EA.Planner.confirm(q, population="human")
    run = Run(DRUG, [DRUG], ["eng"], qs, "dev", {"why": "test"}, out_dir=tempfile.mkdtemp(), llm=llm)
    run.run_all()
    assert not any("Rats" in f["fact"] for f in run.state["ledger"].values())   # filtered at triage, never read
    t = run.state["triage"]["MED:11"]                                   # the rat paper: a scope filter, not off-target
    assert not t["off_target"] and "q2" in t["outside_scope"] and not t["read_deeper"]
    assert run.summary()["outside_scope"] >= 1
    # a fact outside the scope that still reaches the ledger is marked, never used in the briefing
    rec = run.state["records"]["MED:11"]
    run.facts_from(rec, [{"question": "q2", "fact": "Rats got 25 mg/kg.", "study_type": "animal study", "species": "rat",
                          "quote": "Rats received testamide 25 mg/kg daily for four weeks."},
                         {"question": "q2", "fact": "Cells were exposed.", "study_type": "in vitro study", "species": "animal",
                          "quote": "Rats received testamide 25 mg/kg daily for four weeks."}])
    run.check(); run.brief()
    rat = next(f for f in run.state["ledger"].values() if "Rats got" in f["fact"])
    cell = next(f for f in run.state["ledger"].values() if "Cells" in f["fact"])
    assert rat["species"] == "animal" and cell["species"] == "in vitro"           # lab study never counts as animal
    assert rat["status"] == cell["status"] == "out of scope"
    used = [fid for a in run.state["briefing"]["answers"].values() for fid in a["fact_ids"]]
    assert not any(run.state["ledger"][fid]["paper"] == "MED:11" for fid in used)
    assert "population: people only" in run.state["briefing"]["answers"]["q2"]["scope"]
    assert "Scope you confirmed" in EA.briefing_html(run.state)


def test_briefing_numbers():
    run = run_pipeline()
    real = run.llm.json
    tries = []

    def liar(prompt, label="", **kw):
        if label.startswith("brief q1"):
            tries.append(label)
            fs = re.findall(r"(F\d+) \[verified", prompt)
            return {"answer": "Mild nausea was reported in 4 of 60 patients. Doses of 9999 mg were common.",
                    "points": [{"f": fs[0], "sentence": "Given at 7777 mg."}, {"f": fs[0], "sentence": "A supported point."}],
                    "confidence": "high", "caveat": "c"}
        return real(prompt, label=label, **kw)

    run.llm.json = liar
    run.brief()
    a = run.state["briefing"]["answers"]["q1"]
    assert tries == ["brief q1", "brief q1 (retry: numbers)"]           # one retry naming the numbers
    assert "9999" not in a["answer"] and "4 of 60 patients" in a["answer"]  # the unsupported sentence is dropped
    assert [p["text"] for p in a["points"]] == ["A supported point."]
    assert any("9999" in r for r in a["removed_for_numbers"]) and any("7777" in r for r in a["removed_for_numbers"])
    assert "could not be matched" not in a["answer"]


def test_stress_test_fixes():
    """Lessons from a stress-test run, with made-up names and numbers."""
    # names: registry marks stripped; salt-record common names kept as main names; form words dropped; ';' split
    from evidence_agent.names import clean_synonym, registry_marks
    assert clean_synonym("Gallofix (Salt/Mix)") == "Gallofix" and registry_marks("Gallofix (Salt/Mix)")[1]
    assert clean_synonym("Gallofix (TN)") == "Gallofix" and clean_synonym("Testamide-") == "Testamide"
    assert clean_synonym("Testamide free acid anhydrous") == "Testamide" and clean_synonym("Testamide free base") == "Testamide"
    entries = [{"name": DRUG, "kind": "typed"}, {"name": "Brandex", "kind": None, "salt_form": True},
               {"name": "Testamide sodium", "kind": None}, {"name": "Testamide free", "kind": None}]

    class Sorter:
        calls, current = [], "m"

        def json(self, prompt, **kw):
            return {"related": ["N1", "N2"], "generic": ["N3"]}
    EA.classify_names(Sorter(), DRUG, entries)
    assert entries[1]["cls"] == "generic" and entries[1]["tick"]          # a salt form's common name: a main name
    assert entries[2]["cls"] == "related" and not entries[2]["tick"]      # names the salt itself
    # scope: "in people" means people only, whatever the model proposes
    sc = EA.interpret_question(FakeLLM(), DRUG, "What is the reported incidence of rash in people given testamide?")
    assert sc["population"] == "human" and sc["species"] == ["human"]
    assert EA.interpret_question(None, DRUG, "What happens in cell lines and in mice?")["species"] == ["animal", "in vitro"]
    # consistency: comparable rates far apart are flagged; different denominators are named
    sp = T.spread(["Risk was 1 in 1,500 prescriptions.", "Incidence was 0.9 per million users.",
                   "0.5 cases per million person-days."])
    assert sp["ratio"] > 500 and sp["kind"] == "per person or exposure" and len(sp["kinds"]) == 2
    assert T.spread(["2 per 100,000", "3 per 100,000"])["ratio"] == 1.5
    # evidence size: a population-wide study is shown apart, never added to participants
    z = EA.pipeline.size_summary([{"paper": "a", "n": 12000000, "population": "inhabitants of a region"},
                                  {"paper": "b", "n": 300, "population": "patients"}])
    assert z == "2 studies, 300 participants in total (people 300); population-based: 1 study covering ~12M people"
    # a statement that the paper lacks the answer is not a fact
    run = run_pipeline()
    got = run.facts_from(run.state["records"]["MED:8"], [
        {"question": "q1", "fact": "The text does not report the overall incidence.", "quote": "x"},
        {"question": "q1", "fact": "Headache was the most common adverse event.", "quote": "Headache was the most common adverse event."}])
    assert [f["fact"] for f in got] == ["Headache was the most common adverse event."]


def test_consistency_in_confidence():
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["How often does rash occur in people?"])
    run = Run(DRUG, [DRUG], ["eng"], qs, "dev", {"why": "t"}, out_dir=tempfile.mkdtemp(), llm=llm)
    for i in (1, 2):
        run.state["records"][f"P{i}"] = {"id": f"P{i}", "year": "2000", "title": "t", "language": "eng"}
    f = lambda p, text: {"paper": p, "question": "q1", "status": "verified", "species": "human", "secondary": False,
                         "study_type": "observational study", "controlled": False, "read_from": "full text", "n": 500,
                         "issues": [], "fact": text}
    level, crit = run.confidence_detail([f("P1", "Rash in 1 in 1,500 prescriptions."), f("P2", "Rash in 2 per million users.")], "q1")
    c = {x["name"]: x for x in crit}["Consistency"]
    assert c["status"] == "unmet" and "fold" in c["detail"] and level == "low"


def test_briefing_failure_and_retry():
    run = run_pipeline()
    real = run.llm.json
    run.llm.json = lambda prompt, label="", **kw: None if label.startswith("brief") else real(prompt, label=label, **kw)
    run.brief()
    a = run.state["briefing"]["answers"]["q1"]
    assert a["failed"] and "model service was busy" in a["answer"] and "Retry briefing" in a["answer"]
    run.llm.json = real
    run.retry_brief()
    assert not run.state["briefing"]["answers"]["q1"]["failed"]
    assert len(run.state["ledger"]) and run.state["history"]               # ledger reused, old briefing kept


def test_model_fallback_when_busy():
    import types as PT
    import threading
    import evidence_agent.llm as LL
    from google.genai import types
    old = LL.BACKOFF
    LL.BACKOFF = [0, 0, 0]
    try:
        llm = LL.LLM.__new__(LL.LLM)
        log = []

        def gen(model, contents, config):
            log.append(model)
            if model == LL.MODEL_SETS["dev"][0]:
                raise Exception("503 UNAVAILABLE high demand")
            return PT.SimpleNamespace(text='{"ok": 1}')
        llm.__dict__.update(_types=types, mode="dev", models=list(LL.MODEL_SETS["dev"]), live=list(LL.MODEL_SETS["dev"]),
                            current=LL.MODEL_SETS["dev"][0], no_thinking=set(), calls=[], _lock=threading.Lock(),
                            resting={}, client=PT.SimpleNamespace(models=PT.SimpleNamespace(generate_content=gen)))
        assert llm.json("x", label="brief q1") == {"ok": 1} and log[-1] == LL.MODEL_SETS["dev"][1]
    finally:
        LL.BACKOFF = old


def test_eras_from_earliest_literature():
    counts = {1940: 1, 1950: 1, 1960: 9, 1970: 28, 1980: 107, 1990: 144, 2000: 496, 2010: 1705, 2020: 3778}
    old = net.get_json
    net.get_json = lambda url, params=None, **k: {"hitCount": counts.get(
        int(re.search(r"PUB_YEAR:\[(\d+)", params["query"]).group(1)) // 10 * 10, 0)}
    try:
        eras, _ = EA.literature_eras([DRUG])
    finally:
        net.get_json = old
    assert [e[2] for e in eras] == ["up to 1969", "1970s", "1980s", "1990s", "2000s", "2010s", "2020 onwards"]


def test_rerun_fixes():
    """Second stress test: consistency across studies only, read-in-full wording, eras when counts fail, abstracts
    from PubMed, and a Reader request that times out."""
    # 1. a range inside one paper is not a disagreement; two papers are compared and named
    assert T.spread([("A", "incidence from 0.65 to 1400 per million")])["ratio"] is None
    sp = T.spread([("A", "0.65 to 1400 per million"), ("B", "30 per million")])
    assert {sp["low_source"], sp["high_source"]} == {"A", "B"}
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["How often does rash occur in people?"])
    run = Run(DRUG, [DRUG], ["eng"], qs, "dev", {"why": "t"}, out_dir=tempfile.mkdtemp(), llm=llm)
    for i, au in ((1, "Doe J, Roe K"), (2, "Poe A"), (3, "Rev R")):
        run.state["records"][f"P{i}"] = {"id": f"P{i}", "year": "2000", "title": "t", "language": "eng", "authors": au}
    f = lambda p, text, sec=False, rf="abstract only": {
        "paper": p, "question": "q1", "status": "verified", "species": "human", "secondary": sec, "n": 500,
        "study_type": "observational study", "controlled": False, "read_from": rf, "issues": [], "fact": text}
    review = f("P3", "Incidence ranged from 0.65 to 1400 per million across countries.", sec=True, rf="full text")
    level, crit = run.confidence_detail([f("P1", "Rash in 2 per million users."), f("P2", "Rash in 3 per million users."), review], "q1")
    c = {x["name"]: x for x in crit}
    assert c["Consistency"]["status"] == "met"                              # the review's range is not compared
    assert "1 more paper read in full, but only for second-hand facts" in c["Read in full"]["detail"]
    level, crit = run.confidence_detail([f("P1", "Rash in 2 per million users."), f("P2", "Rash in 1 in 1,000 users.")], "q1")
    c = {x["name"]: x for x in crit}["Consistency"]
    assert c["status"] == "unmet" and "Doe 2000" in c["detail"] and "Poe 2000" in c["detail"]
    # 3. eras: lost counts are asked again; with no counts at all, plain decades (never four wide eras)
    old = net.get_json
    seen = {}

    def flaky(url, params=None, **k):
        lo = int(re.search(r"PUB_YEAR:\[(\d+)", params["query"]).group(1))
        seen[lo] = seen.get(lo, 0) + 1
        return None if seen[lo] == 1 else {"hitCount": 50 if lo >= 1950 else 0}
    try:
        net.get_json = flaky
        eras, counts = EA.literature_eras([DRUG], deadline_s=5)
        assert counts and [e[2] for e in eras][:2] == ["up to 1959", "1960s"] and eras[-1][2] == "2020 onwards"
        net.get_json = lambda *a, **k: None
        eras, counts = EA.literature_eras([DRUG], deadline_s=5)
        assert counts is None and [e[2] for e in eras][:3] == ["up to 1949", "1950s", "1960s"] and len(eras) == 9
    finally:
        net.get_json = old
    # 4. abstracts from PubMed for papers whose record has none
    from evidence_agent import sources as SRC
    xml = (b"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article><Abstract><AbstractText>"
           b"Two patients developed rash after testamide; both recovered within a week of stopping.</AbstractText>"
           b"</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>")
    old_get = net.get
    net.get = lambda url, *a, **k: type("R", (), {"content": xml})() if "eutils" in url else None
    try:
        assert SRC.pubmed_abstracts(["111", "222"]) == {"111": "Two patients developed rash after testamide; both "
                                                               "recovered within a week of stopping."}
    finally:
        net.get = old_get
    # 5. a Reader request that times out is retried once with a shorter extract; if it still fails it is listed
    run = run_pipeline()
    rid = next(i for i in run.to_read_list() if run.may_read(run.state["records"][i]) and run.source_text(run.state["records"][i]))
    run.state["read"].remove(rid)
    real, tries = run.llm.json, []

    def once(prompt, label="", **kw):
        if label.startswith("read") and run.state["records"][rid]["title"] in prompt:
            tries.append(len(prompt))
            if len(tries) == 1:
                return None
        return real(prompt, label=label, **kw)
    run.llm.json = once
    run.read([rid])
    assert len(tries) == 2 and rid in run.state["read"] and rid not in run.state.get("read_failed", {})
    run.state["read"].remove(rid)
    run.llm.json = lambda prompt, label="", **kw: None if label.startswith("read") else real(prompt, label=label, **kw)
    run.read([rid])
    assert rid in run.state["read_failed"]
    why = {u["id"]: u["why"] for u in run.unread()}
    assert "model service didn't answer" in why[rid] and run.summary()["not_read"] >= 1
    assert all(why.values())


def test_many_names():
    """A common medicine: hundreds of registry names. Queries stay short, few names are pre-ticked, and a failed
    language detection is reported, never shown as English with no count."""
    from evidence_agent.sources import names_query, search_names
    many = [DRUG] + [f"Testamide brand {i}" for i in range(400)]
    assert len(search_names(many)) == EA.MAX_SEARCH_NAMES and len(names_query(many)) < 1600
    assert search_names(['Testamide', 'TESTAMIDE', 'Gallo"fix']) == ["Testamide", "Gallo fix"]
    entries = [{"name": DRUG, "kind": "typed", "tick": True}] + [
        {"name": f"Testabrand{chr(65 + i % 26)}{chr(65 + i // 26)}", "kind": "TRADE_NAME" if i < 5 else None, "tick": True}
        for i in range(300)]

    class AllTrade(FakeLLM):
        def json(self, prompt, label="", **kw):
            return {"trade": [n for n, _ in re.findall(r"(N\d+) \| (.*)", prompt)]}
    rows = EA.classify_names(AllTrade(), DRUG, entries)
    ticked = [e for e in rows if e["tick"]]
    assert len(ticked) <= 16 and ticked[0]["name"] == DRUG
    assert sum(e.get("kind") == "TRADE_NAME" for e in ticked) == 5             # ChEMBL trade names come first
    old = net.get_json
    try:
        net.get_json = lambda *a, **k: None                                     # Europe PMC down
        assert EA.detect_languages([DRUG]) == []


        def flaky(url, params=None, **k):                                       # exact German count lost twice
            if "LANG:ger" in params["query"] or "LANG:deu" in params["query"]:
                return None
            return fake_get_json(url, params, **k)
        net.get_json = flaky
        langs = EA.detect_languages([DRUG])
        ger = next(l for l in langs if l["name"] == "German")
        assert ger["sample_only"] and ger["records"] > 0 and all(l["records"] is not None for l in langs)

    finally:
        net.get_json = old


def test_final_mode_timing():
    """Gemma is slow: the request deadline sent to Google is long enough, time limits stretch, requests are smaller."""
    import evidence_agent.llm as LL
    llm = LL.LLM("final", api_key="test-key")
    assert llm.time_scale > 1 and llm.client._api_client._http_options.timeout == 300 * 1000
    assert LL.LLM("dev", api_key="test-key").client._api_client._http_options.timeout == 90 * 1000
    fake = FakeLLM()
    fake.time_scale = 2.5
    qs = EA.check_questions(fake, DRUG, [DRUG], ["What adverse events have been reported?"])
    run = Run(DRUG, [DRUG], ["eng"], qs, "final", {"why": "t"}, out_dir=tempfile.mkdtemp(), llm=fake)
    assert run.settings["triage_batch"] == 5 and run.settings["sceptic_batch"] == 15 and run.slow(100) == 250
    langs = [{"code": "eng", "records": 600}]
    assert EA.estimate(langs, ["eng"], 1, "final")["minutes"] > 5 * EA.estimate(langs, ["eng"], 1, "dev")["minutes"]


def test_investigator_uses_the_ledger():
    """Ask with search off: every checked fact is offered (word matching alone misses 'i.v.' for 'intravenous'),
    a count written as a word is not an unsupported number, a bad number gets one retry, and a model reply of
    'None' is never shown as the answer text."""
    llm = FakeLLM()
    qs = EA.check_questions(llm, DRUG, [DRUG], ["What doses have been given?"])
    run = Run(DRUG, [DRUG], ["eng"], qs, "final", {"why": "t"}, out_dir=tempfile.mkdtemp(), llm=llm)
    for i, (yr, route, dose, text) in enumerate([
            (1993, "i.v.", "400 mg", "Testamide was given as a 400 mg i.v. infusion to 8 volunteers."),
            (1995, "i.v.", "800 mg", "Testamide 800 mg was infused i.v. in 20 healthy volunteers."),
            (2001, "oral", "1200 mg/day", "Oral testamide 1200 mg/day was given for 3 months.")] +
            [(2010 + k, "oral", f"{100 * k} mg", f"Oral testamide {100 * k} mg daily in a cohort.") for k in range(1, 15)]):
        rid = f"P{i}"
        run.state["records"][rid] = {"id": rid, "year": str(yr), "title": f"Study {i}", "language": "eng", "abstract": text}
        run.state["ledger"][f"{rid}#1"] = {"paper": rid, "question": "q1", "fact": text, "route": route, "dose": dose,
                                          "quote": text, "status": "verified", "species": "human", "issues": []}
    labels = run.gather_context("What intravenous doses of testamide have been given to people?", ["intravenous", "dose"])
    assert sum(v[0] == "fact" for v in labels.values()) == 17                    # all 17 checked facts offered
    iv = [lab for lab, v in labels.items() if v[0] == "fact" and "i.v." in v[2]]
    replies = []

    def answer(prompt, label="", **kw):
        if label == "investigator: plan":
            return {"in_scope": True, "why": "t", "keywords": ["intravenous", "dose"]}
        if label == "investigator: answer":
            replies.append(prompt)
            if len(replies) == 1:                                           # first try: an invented number
                return {"answerable": True, "cites": iv, "missing": "None",
                        "answer": "Two i.v. doses were given: 400 mg (1993) and 800 mg (1995) in 99 people."}
            return {"answerable": True, "cites": iv, "missing": "None",
                    "answer": "Two i.v. doses were given: 400 mg to 8 volunteers (1993) and 800 mg to 20 (1995)."}
        return llm.json(prompt, label=label, **kw)
    run.llm.json = answer
    entry = run.ask("What intravenous doses of testamide have been given to people?", search=False)
    assert entry["answer"] and "800 mg" in entry["answer"] and len(replies) == 2 and "99" in replies[1]
    run.llm.json = lambda prompt, label="", **kw: ({"in_scope": True, "keywords": []} if label == "investigator: plan" else
                                                   {"answerable": False, "cites": [], "missing": "None", "answer": ""})
    entry = run.ask("What intravenous doses of testamide have been given to people?", search=False)
    assert entry["answer"] is None and entry["missing"] != "None" and "doesn't answer" in entry["missing"]
    assert "Search for new papers" in entry["missing"]


def test_estimate():
    langs = [{"code": "eng", "records": 900}, {"code": "deu", "records": 45}, {"code": "jpn", "records": 25}]
    full = EA.estimate(langs, ["eng", "deu"], 2, "final")
    capped = EA.estimate(langs, ["eng", "deu"], 2, "final", read_cap=5)
    assert full["triaged"] == 600 + 45 and capped["read"] == 5 and capped["calls"] < full["calls"]
    assert EA.estimate(langs, ["eng"], 1, "dev")["minutes"] < full["minutes"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all offline tests passed")
