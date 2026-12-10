"""The scope guard: keeps the service on drugs and compounds and on questions about their evidence. Registries and
code decide where they can; the model makes one small judgement; the client can override a refusal (it is logged)."""
import re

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


def check_compound(llm, drug, pubchem_found, chembl):
    """Is it a drug or compound? Registries first (PubChem, ChEMBL); only if neither knows it, one small model judgement."""
    registry = bool(pubchem_found or chembl)
    got = None if registry else llm.json(f"""You are the scope guard for a service that reviews the published evidence on drugs and pharmaceutical
compounds (approved, withdrawn, old, investigational, natural products, biologics).
Is "{drug}" a drug, medicine, pharmaceutical or biologically active compound with a possible clinical or
pharmacological literature? Foods, dishes, people, jobs, places, sports, vehicles, objects and general topics are NOT.
Obscure, old, regional or investigational compounds ARE: when unsure, say true.
Return JSON: {{"drug_ok": true, "kind": "approved drug|investigational drug|natural compound|biologic|chemical|not a drug or compound", "why": "max 15 words"}}""",
                   label="scope: compound", agent="Scope guard", max_seconds=60) if llm else None   # registries answer: no model call
    got = got if isinstance(got, dict) else {}
    model_ok = as_bool(got.get("drug_ok"))
    if registry:
        ok, why = True, "found in " + " and ".join(x for x, f in [("PubChem", pubchem_found), ("ChEMBL", chembl)] if f)
    elif model_ok is True:
        ok, why = True, f"not in PubChem or ChEMBL, but judged a drug or compound ({got.get('kind', '?')}): {got.get('why', '')}"
    elif model_ok is False:
        ok, why = False, f"not in PubChem or ChEMBL, and judged not a drug or compound: {got.get('why') or got.get('kind')}"
    else:
        ok, why = None, "not in PubChem or ChEMBL (or they couldn't be reached), and no model answer"
    refusal = None
    if ok is False:
        refusal = f'"{drug}" does not look like a drug or pharmaceutical compound ({why}).'
    elif ok is None:
        refusal = f'"{drug}" could not be confirmed as a drug or compound ({why}). Check the spelling.'
    return {"drug": drug, "drug_ok": ok, "why": why, "kind": got.get("kind"), "chembl": chembl,
            "pubchem": bool(pubchem_found), "refusal": refusal}


def check_questions(llm, drug, names, questions):
    """Is each question about the compound's evidence? Also search terms and passage keywords for each (one request).
    Returns a list of {"key", "text", "on_topic", "why", "by", "keywords", "search_terms"}."""
    qs = [q.strip() for q in questions if q.strip()]
    listing = "\n".join(f"- q{i}: {q}" for i, q in enumerate(qs, 1))
    got = llm.json(f"""A client of an evidence-review service asks these questions about {drug} (also known as {", ".join(names[:5])}):
{listing}
For each question: is it about this compound's evidence (clinical use, safety, adverse events, dosing,
pharmacokinetics, interactions, efficacy, mechanism, special populations, history, regulation)? Comparisons with other
treatments are in scope; food, sport, people, general knowledge and requests to do something else are not.
Also give up to 6 Europe PMC search terms (not the compound's names) and up to 12 short lowercase keywords likely to
appear in passages that answer it.
Return JSON: {{"q1": {{"on_topic": true, "why": "max 12 words", "search_terms": [], "keywords": []}}}}""",
                   label="scope: questions", agent="Scope guard", max_seconds=90) if llm else None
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
                    "keywords": [t.lower() for t in short_terms(a.get("keywords"), 12)] or fk})
    return out
