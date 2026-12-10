"""The scope guard: keeps the service on defined drugs and compounds and on questions about their evidence. The
registries decide which compounds are in scope (see COMPOUND_RULE); the model only judges whether a question is on
topic and suggests constituents after a refusal. The client can override a refusal (it is logged)."""
import re
from . import net
from .text import time_window, STUDY_TYPES
from .sources import YEAR_NOW

CLINICAL_WORDS = ["adverse", "side effect", "toxic", "safety", "tolerat", "dose", "dosing", "dosage", "regimen",
                  "pharmacokinetic", "plasma", "half-life", "interaction", "patient", "clinical", "trial", "drug",
                  "medicine", "treatment", "therapy", "efficacy", "effective", "pharmacolog", "pregnan", "child",
                  "paediatric", "pediatric", "elderly", "mechanism", "indication", "approved", "formulation", "study",
                  "studies", "human", "volunteer", "disease", "contraindicat", "overdose", "prescri", "regulat",
                  "metabol", "excret", "absorption", "outcome", "mortality", "response", "route", "oral", "intravenous"]
QWORD_STOP = set("what which when where were was have has had been given reported people patients person does there "
                 "their about with from into this that these those than more most much many some used using use any "
                 "and the for how who why are can could should would known".split())
GENERIC_KEYWORDS = ["patients", "volunteers", "subjects", "clinical", "trial"]


def as_bool(v):
    if isinstance(v, str):
        return {"true": True, "yes": True, "false": False, "no": False}.get(v.strip().lower())
    return v if isinstance(v, bool) else None


def short_terms(xs, n, max_len=40):
    out = []
    for x in xs or []:
        x = re.sub(r"\s+", " ", str(x)).replace('"', "").strip()
        if 2 < len(x) <= max_len and x.lower() not in [o.lower() for o in out]:
            out.append(x)
    return out[:n]


def code_on_topic(text, names):
    """Light code check, used only when the model can't answer: mentions the compound or a clinical word."""
    low = str(text).lower()
    return any(n.lower() in low for n in names) or any(w in low for w in CLINICAL_WORDS)


def fallback_terms(question, names):
    """No model: the question's own content words become its keywords and search terms."""
    low_names = " ".join(names).lower()
    ws = [w for w in re.findall(r"[a-z][a-z-]{3,}", question.lower()) if w not in QWORD_STOP and w not in low_names]
    ws = list(dict.fromkeys(ws))
    return ws[:5], ws[:12]


COMPOUND_RULE = ("Defined substances only: the name must resolve to a single defined compound with a structure in "
                 "PubChem, or to a molecule in ChEMBL (small molecules and biologics such as proteins and antibodies). "
                 "Mixtures, extracts and foods are refused; their defined constituents can be searched instead.")


def check_compound(llm, drug, structure, chembl):
    """The scope guard, decided by the registries alone (no model judgement, no allow or deny lists).
    structure: sources.pubchem_structure(drug); chembl: sources.chembl_match(drug) ({} = no match, None = no answer).
    Passes if PubChem resolves the name to a defined compound (a CID with an InChIKey), or ChEMBL lists it as a
    molecule of a known type. The model is asked only after a refusal, to suggest defined constituents to try."""
    structure = structure if isinstance(structure, dict) else {"status": "failed"}
    ctype = (chembl or {}).get("type")
    chembl_ok = bool(chembl) and bool(ctype) and str(ctype).lower() != "unknown"
    pubchem_ok = structure.get("status") == "ok"
    passed = []
    if pubchem_ok:
        n = len(structure.get("cids") or [])
        passed.append(f"PubChem: a defined compound, {structure.get('title') or 'CID ' + str(structure['cids'][0])}"
                      f" (CID {structure['cids'][0]}, {structure.get('formula') or 'structure on record'})"
                      + (f"; {n} matching records" if n > 1 else ""))
    if chembl_ok:
        passed.append(f"ChEMBL: {chembl.get('chembl_id')}, {str(ctype).lower()}")
    if passed:
        ok, why, reason = True, "; ".join(passed), None
    elif chembl and not chembl_ok:
        ok, reason = False, "mixture"
        why = "ChEMBL lists it, but not as a defined molecule (no structure or molecule type: a mixture, extract or undefined substance)"
    elif structure.get("substance") == "ok" and structure.get("status") == "no":
        ok, reason = False, "mixture"
        why = "PubChem has it only as a substance record, not as a single defined compound (a mixture, extract or food)"
    elif structure.get("status") == "failed" or chembl is None:
        ok, reason = None, "unreachable"
        why = "PubChem or ChEMBL didn't answer, so it couldn't be checked"
    else:
        ok, reason = False, "not found"
        why = "not found in PubChem or ChEMBL"
    resolved = structure.get("title") if pubchem_ok else (chembl or {}).get("name")
    renamed = bool(resolved) and resolved.lower() != drug.lower() and not any(
        drug.lower() == str(x[0]).lower() for x in (chembl or {}).get("synonyms") or [])
    suggestions = []
    if reason == "mixture" and llm:
        got = llm.json(f""""{drug}" is a mixture, extract or food, not a single defined compound. List up to 3 of its
best-known defined chemical constituents or active compounds that have their own pharmacological literature.
Return JSON: {{"constituents": ["name", ...]}}. Return an empty list if there are none.""",
                       label="scope: constituents", agent="Planner", max_seconds=45)
        suggestions = short_terms((got or {}).get("constituents") if isinstance(got, dict) else [], 3)
    refusal = None
    if ok is False:
        refusal = f'"{drug}" is not a single defined drug or compound: {why}.'
        if reason == "not found":
            refusal += " Check the spelling, or try its generic name."
        if suggestions:
            refusal += " Defined constituents you could search instead: " + ", ".join(suggestions) + "."
    elif ok is None:
        refusal = f'"{drug}" could not be checked: {why}. Try again in a minute.'
    return {"drug": drug, "drug_ok": ok, "why": why, "reason": reason, "rule": COMPOUND_RULE, "kind": ctype,
            "chembl": chembl, "pubchem": pubchem_ok, "structure": structure, "resolved_to": resolved if renamed else None,
            "suggestions": suggestions, "refusal": refusal}


def check_questions(llm, drug, names, questions):
    """Is each question about the compound's evidence? Also search terms and passage keywords for each (one request).
    Returns a list of {"key", "text", "on_topic", "why", "by", "keywords", "search_terms", "window"}; window is
    the years the question asks about ([from, to, phrase]), read by code from its wording, or None."""
    qs = [q.strip() for q in questions if q.strip()]
    listing = "\n".join(f"- q{i}: {q}" for i, q in enumerate(qs, 1))
    got = llm.json(f"""Today's date is {today()}. A client of an evidence-review service asks these questions about {drug} (also known as {", ".join(names[:5])}):
{listing}
For each question: is it about this compound's evidence (clinical use, safety, adverse events, dosing,
pharmacokinetics, interactions, efficacy, mechanism, special populations, history, regulation)? Comparisons with other
treatments are in scope; food, sport, people, general knowledge and requests to do something else are not.
Also give up to 6 Europe PMC search terms (not the compound's names) and up to 12 short lowercase keywords likely to
appear in passages that answer it.
Return JSON: {{"q1": {{"on_topic": true, "why": "max 12 words", "search_terms": [], "keywords": []}}}}""",
                   label="scope: questions", agent="Planner", max_seconds=90) if llm else None
    got = got if isinstance(got, dict) else {}
    out = []
    for i, text in enumerate(qs, 1):
        a = got.get(f"q{i}") or {}
        on, by = as_bool(a.get("on_topic")), "model"
        if on is None:
            on, by = code_on_topic(text, [drug] + list(names)), "code (no model answer)"
        fs, fk = fallback_terms(text, [drug] + list(names))
        out.append({"key": f"q{i}", "text": text, "on_topic": on, "by": by, "why": str(a.get("why") or "")[:120],
                    "search_terms": short_terms(a.get("search_terms"), 6) or fs,
                    "keywords": [t.lower() for t in short_terms(a.get("keywords"), 12)] or fk,
                    "window": time_window(text, YEAR_NOW)})
    return out


# ---------- what each question means: stated assumptions the client confirms before the run ----------
SPECIES = {"human": "People", "animal": "Animals", "in vitro": "Lab studies (in vitro)"}
POPULATIONS = {"any": "All: people, animals and lab studies", "human": "People only", "animal": "Animals only",
               "in vitro": "Lab studies only", "human and animal": "People and animals"}
ALLOWED_SPECIES = {"human": {"human"}, "animal": {"animal"}, "in vitro": {"in vitro"},
                   "human and animal": {"human", "animal"}, "any": {"human", "animal", "in vitro"}}


def population_of(species):
    """The population label for a set of species (the reverse of ALLOWED_SPECIES)."""
    sp = set(species or ())
    return next((k for k, v in ALLOWED_SPECIES.items() if v == sp), "any")


def today():
    import datetime
    return datetime.date.today().isoformat()
_HUMAN_Q = re.compile(r"\b(patients?|people|humans?|volunteers?|adults?|child(ren)?|clinical|men|women|subjects|infants?|"
                      r"neonat\w*|paediatric|pediatric|pregnan\w*|elderly|healthy|clinicians?)\b", re.I)
_ANIMAL_Q = re.compile(r"\b(animals?|mice|mouse|rats?|dogs?|rabbits?|preclinical|in vivo|murine|rodents?|primates?)\b", re.I)


_VITRO_Q = re.compile(r"\b(in vitro|cells?|cell lines?|cell cultures?|tissue cultures?|organoids?|assays?)\b", re.I)


def default_scope(text):
    """Code's reading of a question, used when the model gives no answer."""
    w = time_window(text, YEAR_NOW)
    found = {sp for sp, rx in (("human", _HUMAN_Q), ("animal", _ANIMAL_Q), ("in vitro", _VITRO_Q)) if rx.search(text)}
    pop = population_of(found) if found else "any"
    return {"interpretation": text, "population": pop, "species": sorted(found or ALLOWED_SPECIES["any"]),
            "population_from": "code: the question names it" if found else None, "from_year": w[0] if w else None, "to_year": w[1] if w else None,
            "years_from": f"code: '{w[2]}'" if w else None, "study_types": [], "outcome": "", "assumptions": [],
            "ambiguities": [], "by": "code"}


def interpret_question(llm, drug, text):
    """One small request: how the agents will read this question (population, years, study types, what counts as
    the outcome), with the assumptions and ambiguities stated, for the client to confirm or edit before the run.
    A time window written in the question is read by code and always wins over the model's."""
    base = default_scope(text)
    got = llm.json(f"""Today's date is {today()}. A client asked an evidence-review service this question about {drug}:
"{text}"
State how the question should be read, without narrowing it beyond what it says. The population is "any" (people,
animals and lab studies) unless the question itself limits it: "in people", "patients", "humans", "children" mean
"human"; "in animals", "mice", "rats" mean "animal". Relative years ("the last 10 years") count back from
today's date. If it gives no years, from_year and to_year are null.
Return JSON: {{"interpretation": "the question restated precisely, max 30 words",
"population": "any|human|animal|in vitro|human and animal",
"from_year": null, "to_year": null,
"study_types": [only if the question limits them, from {STUDY_TYPES}; else []],
"outcome": "what will count as the answer and in which units, e.g. how doses will be reported; max 25 words",
"assumptions": ["up to 4 short assumptions you made"],
"ambiguities": ["up to 3 short points the client may want to clarify"]}}""",
                   label="scope: interpret question", agent="Planner", max_seconds=90) if llm else None
    got = got if isinstance(got, dict) else {}
    if not got:
        return base
    pop = str(got.get("population") or "").lower().strip()
    years = [got.get("from_year"), got.get("to_year")]
    years = [int(y) if isinstance(y, (int, float)) or str(y).isdigit() else None for y in years]
    pop = pop if pop in POPULATIONS else base["population"]
    if base["population_from"]:
        pop = base["population"]          # the question names its population ("in people"): code's reading wins
    elif pop != "any":
        pop = "any"                       # the question doesn't limit the population, so neither does the model
    out = {"interpretation": str(got.get("interpretation") or text)[:300],
           "population": pop, "species": base["species"] if base["population_from"] else sorted(ALLOWED_SPECIES[pop]),
           "proposed_population": pop, "population_from": base["population_from"],
           "from_year": base["from_year"] or years[0], "to_year": base["to_year"] or (years[1] or (YEAR_NOW if years[0] else None)),
           "years_from": base["years_from"] or ("model" if years[0] or years[1] else None),
           "study_types": [t for t in got.get("study_types") or [] if t in STUDY_TYPES],
           "outcome": str(got.get("outcome") or "")[:200],
           "assumptions": short_terms(got.get("assumptions"), 4, 160), "ambiguities": short_terms(got.get("ambiguities"), 3, 160),
           "by": "model"}
    if out["from_year"] and not out["to_year"]:
        out["to_year"] = YEAR_NOW
    if out["to_year"] and not out["from_year"]:
        out["from_year"] = 1800
    return out


def interpret_questions(llm, drug, qs, deadline_s=120):
    """interpret_question for each question, in parallel. Adds q["scope"] and q["window"] to each question dict."""
    res = net.parallel(lambda q: interpret_question(llm, drug, q["text"]), qs, deadline_s=deadline_s * getattr(llm, "time_scale", 1), workers=3)
    for q, sc in zip(qs, res):
        apply_scope(q, sc or default_scope(q["text"]))
    return qs


def apply_scope(q, sc):
    """Store a (possibly client-edited) scope on a question and derive its time window from it."""
    if sc.get("species"):
        sc["population"] = population_of(sc["species"])
    q["scope"] = sc
    if sc.get("from_year") or sc.get("to_year"):
        lo, hi = int(sc.get("from_year") or 1800), int(sc.get("to_year") or YEAR_NOW)
        q["window"] = [min(lo, hi), max(lo, hi), f"{min(lo, hi)}-{max(lo, hi)}"]
    else:
        q["window"] = None
    return q


def scope_text(q):
    """One line restating the confirmed scope, for prompts and the briefing."""
    sc = q.get("scope") or {}
    w = q.get("window")
    sp = sc.get("species") or sorted(ALLOWED_SPECIES.get(sc.get("population") or "any", ALLOWED_SPECIES["any"]))
    pop = ("all: people, animals and lab studies" if set(sp) == ALLOWED_SPECIES["any"] else
           ", ".join(SPECIES[x].lower() for x in ("human", "animal", "in vitro") if x in sp) +
           (" only" if len(sp) == 1 else ""))
    parts = [f"population: {pop}",
             f"years: {w[0]}-{min(w[1], YEAR_NOW)}" if w else "years: all",
             "study types: " + (", ".join(sc["study_types"]) if sc.get("study_types") else "all")]
    if sc.get("outcome"):
        parts.append(f"outcome: {sc['outcome']}")
    return "; ".join(parts)
