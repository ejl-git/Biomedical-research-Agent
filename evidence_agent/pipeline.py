"""The run: Scout, Triage agent, Librarian, Reader, Sceptic and Briefing, then the Investigator for free questions.

One Run object holds one compound's evidence (state) and is saved as JSON. Code does the searching, filtering and
checking; the model gets small single tasks with short JSON replies, and every model step has a code fallback.
Network calls run in parallel with time limits. Nothing here asks for input or knows about any particular compound."""
import os
import re
import json
import time
import threading
import csv
import io
import urllib.parse

from . import net
from .llm import LLM, now
from .text import (words, overlap, numbers, to_num, dose_arithmetic_ok, is_second_hand, STUDY_TYPES,
                   CONTROLLED, time_window, spread)
from .sources import (epmc_search, epmc_references, epmc_enrich, pubmed_abstracts, full_text, pdf_text, pdf_chunks, pick_passages,
                      names_query, YEAR_NOW)
from .literature import literature_eras, lang_name, lang_key, lang_query
from .scope import code_on_topic, GENERIC_KEYWORDS, short_terms, ALLOWED_SPECIES, scope_text, today
from .render import citation, reading_level, short_cite

STAGES = ["scout", "triage", "library", "read", "check", "brief"]
STAGE_LABELS = {"scout": "Scout: searching every era and language", "triage": "Triage agent: skimming titles and abstracts",
                "library": "Librarian: fetching free copies, drafting requests", "read": "Reader: reading papers",
                "check": "Sceptic: checking every fact", "brief": "Briefing: writing the cited answers"}
# triage_cap / read_cap: None means every paper (the default). A client can set a cap to limit time and cost.
DEFAULTS = {"triage_cap": None, "triage_batch": 10, "min_foreign": 8, "read_cap": None, "page_size": 25,
            "passage_chars": 3500, "overlap_threshold": 0.70, "min_n": {"human": 20, "animal": 10, "in vitro": None},
            "consistency_ratio": 10, "enrich_max": 30,
            "model_workers": 2, "contact_email": "", "max_language_queries": 12, "sceptic_batch": 40,
            "brief_max_facts": 60, "page_size_names": 100, "resolver_url": "", "spend_limit_per_paper": 0.0}
# Status of a paper with no free copy: NEEDED -> REQUESTED (the client marks it, saying how) -> RECEIVED (PDF uploaded)
ROUTES = {"publisher": "publisher site (pay per view or subscription)", "library": "library link resolver",
          "ill": "interlibrary loan / document delivery", "author": "e-mail to the author", "other": "other"}
SECONDS_PER_CALL = {"dev": 4, "final": 75}       # rough, for the estimate shown before a run (measured averages)
# Gemma (Final mode) is far slower per request: smaller requests, so each finishes well inside its time limit
MODE_SETTINGS = {"final": {"triage_batch": 5, "sceptic_batch": 15, "brief_max_facts": 30}}
HUMAN_WORDS = ["patients", "patient", "volunteers", "subjects", "women", "men", "clinical", "children", "healthy"]
ISSUES = {"duplicate_of": "major", "conflicts_with": "major", "animal_not_human": "major", "per_kg_vs_total": "major",
          "not_about_drug": "major", "overstated": "major", "single_small_study": "minor", "dose_unclear": "minor",
          "heterogeneous": "minor"}


NOT_A_FACT = re.compile(r"\b(?:does|do|did) not (?:report|mention|provide|state|describe|specify|give|include|contain)|"
                        r"\b(?:is|are|was|were) not (?:reported|mentioned|provided|stated|described|specified|given)|"
                        r"\bno (?:data|information|details?) (?:on|about|regarding|is|are|was)|"
                        r"\b(?:cannot|could not|can't) be determined from|\bnot available in the (?:text|paper|abstract)", re.I)
POPULATION_WORDS = re.compile(r"inhabitants|population|nationwide|registry|registries|database|person-?years|"
                              r"prescriptions|catchment|served by|million|insured", re.I)


def size_summary(facts):
    """'3 studies, 164 participants in total (people 120, animals 44); size not reported for 1; population-based:
    1 study covering ~15M people'. One size per paper (the largest n its facts give). A population-wide study (a
    region's inhabitants, a registry, a prescription database) is shown apart, never added to participants."""
    by_paper = {}
    for f in facts:
        p = by_paper.setdefault(f["paper"], {"n": None, "species": f.get("species") or "human", "population": False})
        if f.get("n") and (p["n"] or 0) < f["n"]:
            p["n"] = f["n"]
        if POPULATION_WORDS.search(str(f.get("population") or "")) and (f.get("n") or 0) >= 10000:
            p["population"] = True
    if not by_paper:
        return ""
    pops = [p for p in by_paper.values() if p["population"]]
    known = [p for p in by_paper.values() if p["n"] and not p["population"]]
    sp = {}
    for p in known:
        sp[p["species"]] = sp.get(p["species"], 0) + p["n"]
    names = {"human": "people", "animal": "animals", "in vitro": "lab samples"}
    out = plural(len(by_paper), "study", "studies")
    if known:
        out += f", {sum(sp.values()):,} participants in total (" + ", ".join(f"{names.get(k, k)} {v:,}" for k, v in sorted(sp.items())) + ")"
    unknown = len(by_paper) - len(known) - len(pops)
    if unknown:
        out += f"; size not reported for {unknown}"
    if pops:
        out += f"; population-based: {plural(len(pops), 'study', 'studies')} covering ~{human_number(sum(p['n'] for p in pops))} people"
    return out


def human_number(n):
    return f"{n / 1e6:.1f}M".replace(".0M", "M") if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e4 else f"{n:,}"


def plural(n, one, many=None):
    return f"{n} {one if n == 1 else (many or one + 's')}"


def run_name(drug):
    return re.sub(r"[^a-z0-9]+", "_", str(drug).strip().lower()).strip("_") or "compound"


class Run:
    def __init__(self, drug, names, languages, questions, mode, scope=None, settings=None, out_dir="runs",
                 llm=None, state=None):
        """drug: the compound; names: the names the client ticked; languages: ISO codes the client ticked;
        questions: from scope.check_questions; mode: 'dev' or 'final'."""
        self.settings = dict(DEFAULTS, **MODE_SETTINGS.get(mode, {}), **(settings or {}))
        self.mode = mode
        self.state = state or {
            "meta": {"drug": drug, "names": list(names), "languages": list(languages), "questions": list(questions),
                     "mode": mode, "scope": scope, "created": now(), "done": [], "errors": {}},
            "records": {}, "coverage": [], "triage": {}, "library": {}, "outbox": [], "translation_queue": [],
            "inbox": {}, "ledger": {}, "read": [], "briefing": None, "history": [], "trace": [], "calls": [], "asks": []}
        self.state["meta"]["mode"] = mode
        self.state["meta"]["languages"] = list(dict.fromkeys(lang_key(c) for c in self.state["meta"]["languages"]))
        for q in self.state["meta"]["questions"]:          # a time window stated in the question ("last 50 years")
            if "window" not in q:
                q["window"] = time_window(q["text"], YEAR_NOW)
        self.llm = llm or LLM(mode, call_log=self.state["calls"])
        self.llm.calls = self.state["calls"]
        self.path = os.path.join(out_dir, f"{run_name(self.drug)}_{mode}.json")
        self.status = []                      # progress lines for the app: (time, agent, message)
        self.on_progress = None
        self.lock = threading.RLock()

    # ---------- basics ----------
    @property
    def meta(self):
        return self.state["meta"]

    @property
    def drug(self):
        return self.meta["drug"]

    @property
    def names(self):
        return self.meta["names"]

    @property
    def questions(self):
        return {q["key"]: q for q in self.meta["questions"]}

    @property
    def window(self):
        """Years the run covers: the span of the questions' time windows, or None if any question has none."""
        ws = [q.get("window") for q in self.questions.values()]
        if not ws or not all(ws):
            return None
        return [min(w[0] for w in ws), max(w[1] for w in ws)]

    def qlist(self):
        """The questions with the scope the client confirmed, for the agents' prompts."""
        return "\n".join(f"- {k}: {q['text']}\n  (confirmed scope: {scope_text(q)})" for k, q in self.questions.items())

    def allowed_species(self, key):
        """Which kinds of study the client said a question covers. Without a confirmed scope: people and animals."""
        sc = self.questions[key].get("scope") or {}
        if sc.get("species"):
            return set(sc["species"])
        return ALLOWED_SPECIES.get(sc.get("population") or "any", ALLOWED_SPECIES["any"])

    def in_window(self, rec, key):
        """Is this paper inside the years question `key` asks about? Papers with no year are kept."""
        w = self.questions[key].get("window")
        y = str(rec.get("year", ""))
        return not w or not y.isdigit() or w[0] <= int(y) <= w[1]

    def clip(self, lo, hi):
        """An era clipped to the run's window, or None if it falls outside."""
        w = self.window
        lo, hi = (max(lo, w[0]), min(hi, w[1])) if w else (lo, hi)
        return (lo, min(hi, YEAR_NOW)) if lo <= min(hi, YEAR_NOW) else None

    def keywords(self, key=None):
        qs = [self.questions[key]] if key else self.questions.values()
        return sorted({k for q in qs for k in q["keywords"]} | set(GENERIC_KEYWORDS))

    def progress(self, agent, message):
        self.status.append((now(), agent, message))
        self.log(agent, "progress", message)
        if self.on_progress:
            try:
                self.on_progress(agent, message)
            except Exception:
                pass

    def log(self, agent, action, detail):
        self.state["trace"].append({"time": now(), "agent": agent, "model": self.llm.current, "action": action,
                                    "detail": detail})

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.meta["saved"] = now()
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1, default=str)
        os.replace(tmp, self.path)

    @classmethod
    def from_state(cls, state, mode=None, out_dir="runs", llm=None, settings=None):
        m = state["meta"]
        return cls(m["drug"], m["names"], m["languages"], m["questions"], mode or m.get("mode", "dev"),
                   m.get("scope"), settings, out_dir, llm, state)

    def slow(self, seconds):
        """A time limit for model work, stretched in Final mode (Gemma is much slower per request)."""
        return seconds * getattr(self.llm, "time_scale", 1)

    def names_drug(self, rec):
        text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
        return any(n.lower() in text for n in self.names)

    def add_record(self, rec, found_via):
        lang = rec["language"] = lang_key(rec.get("language") or "eng")   # 'ger' and 'deu' are one language
        if lang not in self.meta["languages"] and rec["id"] not in self.state["records"]:
            return None                                     # a language the client didn't choose
        old = self.state["records"].get(rec["id"])
        if old:
            for k, v in rec.items():
                if v and not old.get(k):
                    old[k] = v
            if found_via not in old["found_via"]:
                old["found_via"].append(found_via)
            return old
        rec["found_via"] = [found_via]
        self.state["records"][rec["id"]] = rec
        return rec

    def era_of(self, rec):
        y = str(rec.get("year", ""))
        if not y.isdigit():
            return "unknown"
        return next((label for lo, hi, label in self.meta["eras"] if lo <= int(y) <= hi), "unknown")

    @staticmethod
    def is_english(rec):
        return (rec.get("language") or "eng").lower() in ("eng", "en", "english", "")

    def may_read(self, rec):
        """The translation rule, in code: untranslated non-English text is never read as evidence."""
        return self.is_english(rec) or bool(rec.get("expert_translated"))

    @staticmethod
    def source_text(rec):
        return rec.get("text") or rec.get("abstract") or ""

    def run_all(self, stages=None, on_progress=None):
        if on_progress:
            self.on_progress = on_progress
        for stage in stages or STAGES:
            t0 = time.time()
            self.progress(stage, STAGE_LABELS[stage])
            try:
                getattr(self, stage)()
                if stage not in self.meta["done"]:
                    self.meta["done"].append(stage)
                self.meta["errors"].pop(stage, None)
            except Exception as e:                           # one failed stage is reported, the run carries on
                self.meta["errors"][stage] = f"{type(e).__name__}: {e}"
                self.progress(stage, f"failed: {e}")
            self.meta.setdefault("stage_seconds", {})[stage] = round(time.time() - t0, 1)
            self.save()

    # ---------- 1. Scout ----------
    def lang_filter(self):
        langs = self.meta["languages"]
        return "" if not langs else " AND (" + " OR ".join(lang_query(c) for c in langs) + ")"

    def coverage_table(self):
        rows = {}
        for r in self.state["records"].values():
            key = (self.era_of(r), lang_key(r.get("language") or "eng"))
            rows[key] = rows.get(key, 0) + 1
        return {e[2]: {c: rows.get((e[2], c), 0) for c in self.meta["languages"]} for e in self.meta["eras"]}

    def scout(self):
        s, names = self.settings, self.names
        nq = names_query(names)
        if not self.meta.get("eras"):
            self.progress("Scout", "Working out the eras from the compound's own publication record")
            self.meta["eras"], self.meta["decade_counts"] = literature_eras(names, window=self.window)
        eras = self.meta["eras"]
        topic = self.topic_query()
        other = [c for c in self.meta["languages"] if c != "eng"][:s["max_language_queries"]]
        jobs = []
        if self.window:
            self.progress("Scout", f"The questions ask about {self.window[0]}-{self.window[1]}: searching those years")
        for lo, hi, label in eras:
            span = self.clip(lo, hi)
            if not span:
                continue
            lo, hi = span
            if "eng" in self.meta["languages"]:      # English: the names alone, and the names with the questions' topics
                jobs.append((f"({nq}) AND LANG:eng", lo, hi, f"{label}, English", s["page_size_names"]))
                if topic:
                    jobs.append((f"({nq}) AND ({topic}) AND LANG:eng", lo, hi, f"{label}, English, on-topic", s["page_size"]))
        # Other languages hold far fewer papers: one search per language over the whole span (up to 200 each);
        # gap filling below goes era by era only where a language has more papers than that search returned.
        span = self.clip(eras[0][0], eras[-1][1]) if eras else None
        for c in other:
            if span:
                jobs.append((f"({nq}) AND {lang_query(c)}", span[0], span[1], f"all years, {lang_name(c)}", 2 * s["page_size_names"]))
        self.progress("Scout", f"Sweep: {len(jobs)} searches in parallel ({len(eras)} eras: "
                               f"{', '.join(e[2] for e in eras)}; English by era, {len(other)} other language(s) over all years)")
        net_mark = len(net.FAILURES)
        results = net.parallel(lambda j: epmc_search(j[0], j[1], j[2], j[4]), jobs, deadline_s=240)
        sweep = []
        truncated = set()
        for (q, lo, hi, desc, size), res in zip(jobs, results):
            recs, hits = res if res else ([], None)
            kept = [r for r in (self.add_record(x, f"sweep: {desc}") for x in recs) if r]
            sweep.append({"search": desc, "hits": hits, "kept": len(kept)})
            if desc.startswith("all years, ") and (hits is None or hits > len(recs)):
                truncated.add(desc.split(", ", 1)[1])
        self.meta["sweep"] = sweep
        self.progress("Scout", f"Sweep done: {len(self.state['records'])} papers in the pool")
        # Reference lists of the most-cited reviews: the classic way older papers turn up
        reviews = sorted([r for r in self.state["records"].values() if "Review" in str(r.get("pub_types"))
                          and r["id"].startswith("MED:")], key=lambda r: -int(r.get("cited_by") or 0))[:3]
        refs = net.parallel(lambda r: epmc_references(r["id"]), reviews, deadline_s=90)
        before = len(self.state["records"])
        for r, lst in zip(reviews, refs):
            for x in lst or []:
                self.add_record(x, f"reference list of {r['id']}")
        self.progress("Scout", f"Followed the reference lists of {len(reviews)} review(s): "
                               f"{len(self.state['records']) - before} new papers")
        cov = self.coverage_table()
        self.state["coverage"].append({"after": "sweep", "table": cov})
        # Coverage gaps: thin era x language cells get a simpler names-only search (code), then the Scout agent
        # suggests up to 3 more searches from the coverage table (one small model request), which code runs.
        first = (self.meta.get("decade_counts") or [[1800]])[0][0]
        thin = [(e, c) for e in eras for c in self.meta["languages"] if cov[e[2]][c] < 3 and e[1] >= first and self.clip(e[0], e[1])
                and (c == "eng" or lang_name(c) in truncated)]
        jobs = [(f"({nq}) AND {lang_query(c)}", *self.clip(e[0], e[1]), f"gap: {e[2]}, {lang_name(c)}") for e, c in thin][:24]
        before = len(self.state["records"])
        res = net.parallel(lambda j: epmc_search(j[0], j[1], j[2], s["page_size_names"]), jobs, deadline_s=180)
        for j, rr in zip(jobs, res):
            for x in (rr or ([], None))[0]:
                self.add_record(x, j[3])
        table_txt = "\n".join(f"{era}: " + ", ".join(f"{lang_name(c)} {n}" for c, n in row.items()) for era, row in self.coverage_table().items())
        got = self.llm.json(f"""You are a literature scout for the compound {self.drug} (names: {", ".join(names[:8])}).
Questions: {"; ".join(q["text"] for q in self.questions.values())}
{f"The questions ask about {self.window[0]}-{self.window[1]} only." if self.window else ""}
Papers found so far per era and language:
{table_txt}
Suggest up to 3 extra Europe PMC searches that could fill thin cells (e.g. a single name, a trade name, a broader topic).
Return JSON: [{{"terms": "search words without the compound's names", "name": "one of the names", "from_year": 1950, "to_year": 1990, "language": "ISO 639-2 code or empty"}}]""",
                            label="scout: fill gaps", agent="Scout")
        extra = []
        for g in (got if isinstance(got, list) else [])[:3]:
            if not isinstance(g, dict):
                continue
            nm = next((n for n in names if n.lower() == str(g.get("name") or "").lower()), None)
            terms = " ".join(words(str(g.get("terms") or "")))[:80]
            q = f'"{nm}"' if nm else f"({nq})"
            q += f" AND ({terms})" if terms else ""
            lang = lang_key(g.get("language")) if g.get("language") else ""
            q += f" AND {lang_query(lang)}" if lang in self.meta["languages"] else self.lang_filter()
            span = self.clip(int(to_num(g.get("from_year")) or 1800), int(to_num(g.get("to_year")) or YEAR_NOW))
            if span:
                extra.append((q, span[0], span[1], f"scout agent: {terms or nm or 'names'}"))
        res = net.parallel(lambda j: epmc_search(j[0], j[1], j[2], s["page_size"]), extra, deadline_s=120)
        for j, rr in zip(extra, res):
            for x in (rr or ([], None))[0]:
                self.add_record(x, j[3])
        added = len(self.state["records"]) - before
        self.state["coverage"].append({"after": "gap filling", "table": self.coverage_table()})
        self.progress("Scout", f"Gap filling: {len(thin)} thin era/language cells, {len(extra)} agent searches, {added} papers added")
        # Papers with no abstract in their record (reference-list papers, older papers): PubMed first (one request
        # for up to 200), then Europe PMC one by one for the rest (in parallel, within a time limit)
        todo = sorted([r for r in self.state["records"].values() if not r.get("abstract") and not r.get("enrich_tried")
                       and any(n.lower() in r["title"].lower() for n in names)],
                      key=lambda r: r.get("year") or "9999")
        from_pubmed = pubmed_abstracts([r["pmid"] for r in todo if r.get("pmid")]) if todo else {}
        for r in todo:
            if from_pubmed.get(str(r.get("pmid"))):
                r["abstract"], r["abstract_from"] = from_pubmed[str(r["pmid"])], "PubMed"
        rest = [r for r in todo if not r.get("abstract")][:s["enrich_max"]]
        net.parallel(epmc_enrich, rest, deadline_s=120)
        for r in todo:
            r["enrich_tried"] = True
        if todo:
            n_found = sum(bool(r.get("abstract")) for r in todo)
            self.progress("Scout", f"{plural(len(todo), 'paper')} had no abstract in the search results; abstracts found "
                                   f"for {n_found} (PubMed, then Europe PMC). The rest have none on record (common for "
                                   "older papers and letters): they are judged from the title until a copy is obtained")
        self.meta.setdefault("network", {})["scout"] = net.failure_summary(net_mark)
        if self.meta["network"]["scout"]:
            self.progress("Scout", f"Some searches failed after retries: {self.meta['network']['scout']} "
                                   "(the pool may be smaller than it should be; running the stages again retries them)")
        self.off_target_profile()

    def topic_query(self):
        """The questions' search terms as a Europe PMC OR-list of single words and two-word phrases, with the
        compound's names taken out (a phrase such as "<name> dosage" would only match that exact wording)."""
        names = {w for n in self.names for w in words(n)}
        terms = set()
        for q in self.questions.values():
            for t in list(q.get("search_terms") or []) + list(q.get("keywords") or [])[:6]:
                ws = [w for w in words(t) if w not in names and not w.isdigit() and len(w) > 2]
                if 1 <= len(ws) <= 2:
                    terms.add(" ".join(ws))
                else:
                    terms.update(ws[:3])
        return " OR ".join(f'"{t}"' if " " in t else t for t in sorted(terms)[:24])

    def off_target_profile(self):
        """General off-target detection: the model sees titles of papers that name the compound and says whether it
        is also used as a lab reagent, research tool or a different substance, and which words mark those papers."""
        sample = [r for r in self.state["records"].values() if self.names_drug(r)][:40]
        listing = "\n".join(f"- {r['year']} | {r['title'][:150]}" for r in sample)
        got = self.llm.json(f"""Papers that mention {self.drug} (names: {", ".join(self.names[:8])}):
{listing or "(none)"}
Does this compound also appear in papers that are NOT about giving it to people or animals as a drug (e.g. as a
laboratory reagent, fluorescent substrate, research tool, food additive, or a name shared with a different substance)?
Return JSON: {{"off_target_uses": ["short phrases, [] if none"], "words": [up to 10 lowercase words or stems that mark
those papers and rarely appear in clinical papers], "note": "one sentence telling a reviewer what to treat as irrelevant"}}""",
                            label="scout: off-target uses", agent="Scout")
        got = got if isinstance(got, dict) else {}
        uses = short_terms(got.get("off_target_uses"), 6, 80)
        protected = set(self.keywords()) | set(HUMAN_WORDS) | {n.lower() for n in self.names}
        wl = [w.lower() for w in short_terms(got.get("words"), 10, 30)] if uses else []
        wl = [w for w in wl if len(w) >= 3 and not any(w in p or (len(p) >= 4 and p in w) for p in protected)]
        note = str(got.get("note") or "").strip()[:300] or (
            f"Papers where {self.drug} (or one of its names) is used only as a laboratory reagent, research tool or assay "
            "substrate, or where a name refers to a different substance, are irrelevant: mark them off_target.")
        self.meta["off_target"] = {"uses": uses, "words": wl, "note": note, "by": "model" if got else "general rule"}
        self.progress("Scout", "Off-target uses: " + (", ".join(uses) or "none found"))

    # ---------- 2. Triage ----------
    def prefilter_score(self, rec):
        text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
        score = sum(2 for k in self.keywords() if k in text)
        score += 2 * any(w in text.split() for w in HUMAN_WORDS)
        score -= 3 * sum(w in text for w in self.meta.get("off_target", {}).get("words", []))
        return score + (1 if rec.get("abstract") else 0)

    def keyword_triage(self, rec):
        text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
        rel = [k for k, q in self.questions.items() if any(w in text for w in q["keywords"])]
        sc = self.prefilter_score(rec)
        pr = "high" if sc >= 8 else "medium" if sc >= 4 else "low" if rel else "none"
        return {"relevant_to": rel, "priority": pr, "read_deeper": pr in ("high", "medium"), "off_target": False,
                "why": f"keyword fallback (score {sc})", "gist_en": None, "by": "keywords"}

    def pick_sample(self, cands):
        """Balanced sample: non-English papers spread over the languages, a fair share of every era, then the best."""
        s = self.settings
        cands = sorted(cands, key=self.prefilter_score, reverse=True)
        if not s["triage_cap"] or s["triage_cap"] >= len(cands):
            return cands                                    # the default: every paper that names the compound
        by_lang = {}
        for r in cands:
            if not self.is_english(r):
                by_lang.setdefault(r.get("language"), []).append(r)
        chosen, queues = [], [q for q in by_lang.values()]
        while queues and len(chosen) < s["min_foreign"]:
            for qu in list(queues):
                if qu and len(chosen) < s["min_foreign"]:
                    chosen.append(qu.pop(0))
                if not qu:
                    queues.remove(qu)
        quota = max(1, s["triage_cap"] // max(1, len(self.meta["eras"])))
        for _, _, label in self.meta["eras"]:
            have = sum(self.era_of(r) == label for r in chosen)
            for r in cands:
                if have >= quota or len(chosen) >= s["triage_cap"]:
                    break
                if r not in chosen and self.era_of(r) == label:
                    chosen.append(r); have += 1
        chosen += [r for r in cands if r not in chosen][:s["triage_cap"] - len(chosen)]
        return chosen[:s["triage_cap"]]

    def triage(self):
        s = self.settings
        named = [r for r in self.state["records"].values() if self.names_drug(r) and r["id"] not in self.state["triage"]]
        sample = self.pick_sample(named)
        self.progress("Triage agent", f"{len(self.state['records'])} papers -> {len(named)} name the compound -> "
                                      f"{len(sample)} to triage ({sum(not self.is_english(r) for r in sample)} non-English)"
                                      + ("" if len(sample) == len(named) else f", capped at {s['triage_cap']}"))
        qlist = self.qlist()
        note = self.meta.get("off_target", {}).get("note", "")
        batches = [sample[i:i + s["triage_batch"]] for i in range(0, len(sample), s["triage_batch"])]

        def one(batch):
            listing = "\n".join(f"P{k} | {r['year']} | {lang_name(r.get('language'))} | {r['title'][:160]} | "
                                f"{(r.get('abstract') or '(no abstract)')[:350]}" for k, r in enumerate(batch, 1))
            got = self.llm.json(f"""You are triaging papers for a reviewer who must answer these questions about {self.drug}:
{qlist}
Judge each paper from its title and abstract only, the way an experienced reviewer skims.
Note: {note}
Papers:
{listing}
Return a JSON list, one object per paper:
[{{"p": "P1", "relevant_to": [question keys], "priority": "high|medium|low|none", "read_deeper": true,
  "species": "human|animal|in vitro|mixed|unknown", "off_target": false, "why": "max 15 words",
  "gist_en": "ONLY for non-English papers: one-sentence English gist, else null"}}]
species = who or what the paper studied. off_target = true ONLY when the compound is not used as the substance under
study (a lab reagent, assay substrate, research tool, or a different substance with a similar name). Never use
off_target for a paper about the wrong population, years or study type: code applies the confirmed scope itself.
priority high = likely contains data answering a question.""", label="triage batch", agent="Triage agent")
            return got if isinstance(got, list) else None

        answers = net.parallel(one, batches, deadline_s=self.slow(120 + 60 * len(batches) / s["model_workers"]), workers=s["model_workers"])
        by_model = 0
        for batch, got in zip(batches, answers):
            ans = {}
            for a in got or []:
                p = str(a.get("p", "")).upper().lstrip("P") if isinstance(a, dict) else ""
                if p.isdigit() and 0 < int(p) <= len(batch):
                    ans[int(p) - 1] = a
            for i, r in enumerate(batch):
                a = ans.get(i)
                if a is None:
                    t = self.keyword_triage(r)
                else:
                    by_model += 1
                    pr = a.get("priority") if a.get("priority") in ("high", "medium", "low", "none") else "low"
                    off = bool(a.get("off_target"))
                    t = {"relevant_to": [k for k in a.get("relevant_to") or [] if k in self.questions],
                         "priority": "none" if off else pr, "read_deeper": bool(a.get("read_deeper")) and not off,
                         "off_target": off, "why": str(a.get("why") or "")[:150],
                         "gist_en": a.get("gist_en") if not self.is_english(r) else None, "by": "model",
                         "species": str(a.get("species") or "unknown").lower()}
                t["sampled"] = True
                sp = t.get("species")
                if sp in ("human", "animal", "in vitro"):     # the confirmed population is a scope filter, not off-target
                    wrong = [k for k in t["relevant_to"] if sp not in self.allowed_species(k)]
                    if wrong:
                        t["outside_scope"] = {k: f"{sp} study; the question covers {', '.join(sorted(self.allowed_species(k)))}" for k in wrong}
                        t["relevant_to"] = [k for k in t["relevant_to"] if k not in wrong]
                        if not t["relevant_to"]:
                            t["read_deeper"], t["why"] = False, (t["why"] + " (outside the confirmed population)").strip()
                outside = [k for k in t["relevant_to"] if not self.in_window(r, k)]
                if outside:                                  # the question asks about other years
                    t["outside_window"] = outside
                    t["relevant_to"] = [k for k in t["relevant_to"] if k not in outside]
                    if not t["relevant_to"]:
                        t["read_deeper"], t["why"] = False, (t["why"] + " (outside the years asked about)").strip()
                self.state["triage"][r["id"]] = t
        self.progress("Triage agent", f"Triaged {sum(len(b) for b in batches)} papers ({by_model} by the model, the rest "
                                      f"by keywords); {sum(t['read_deeper'] for t in self.state['triage'].values())} worth reading")

    def to_read_list(self):
        """Every paper triage marked worth reading: best priority first, and within a priority the eras take turns,
        so a cap (if the client set one) still spreads the reading over the years."""
        order = {"high": 0, "medium": 1, "low": 2}
        ids = [i for i, t in self.state["triage"].items() if t.get("read_deeper")]
        out = []
        for p in sorted({order.get(self.state["triage"][i]["priority"], 3) for i in ids}):
            by_era = {}
            for i in sorted(ids, key=lambda i: self.state["records"][i].get("year") or ""):
                if order.get(self.state["triage"][i]["priority"], 3) == p:
                    by_era.setdefault(self.era_of(self.state["records"][i]) if self.meta.get("eras") else "", []).append(i)
            queues = list(by_era.values())
            while queues:
                for qu in list(queues):
                    out.append(qu.pop(0))
                    if not qu:
                        queues.remove(qu)
        return out

    # ---------- 3. Librarian ----------
    def fetch_text(self, rec):
        """Free legal full text for one paper (see sources.full_text for the routes tried). Returns a dict for the
        library entry, with a note saying why when no text was found."""
        if rec.get("text"):
            return {"available": True, "route": rec.get("text_route"), "url": None}
        paras, route, note = full_text(rec, self.settings["contact_email"])
        if paras:
            rec["text"] = pick_passages(paras, self.names, self.keywords(), self.settings["passage_chars"])
            rec["text_route"] = route
        return {"available": bool(paras), "route": route if paras else None, "url": None, "note": note}

    def library(self):
        ids = [i for i in self.to_read_list() if i not in self.state["library"]]
        if self.settings["read_cap"]:
            ids = ids[: self.settings["read_cap"] * 2]
        recs = [self.state["records"][i] for i in ids]
        self.progress("Librarian", f"Looking for free legal copies of {len(recs)} papers (in parallel)")
        net_mark = len(net.FAILURES)
        results = net.parallel(self.fetch_text, recs, deadline_s=120 + 20 * len(recs))
        self.meta.setdefault("network", {})["library"] = net.failure_summary(net_mark)
        n_free = n_req = n_tr = 0
        for rec, res in zip(recs, results):
            res = res or {"available": False, "route": None}
            t = self.state["triage"][rec["id"]]
            entry = {"route": res.get("route"), "url": res.get("url"), "text_from": reading_level(rec), "note": res.get("note")}
            n_free += bool(rec.get("text"))
            if not self.is_english(rec):
                if not any(q["record"] == rec["id"] for q in self.state["translation_queue"]):
                    self.state["translation_queue"].append({
                        "record": rec["id"], "language": lang_name(rec.get("language")), "citation": citation(rec),
                        "gist (machine, triage only)": t.get("gist_en"), "why": t.get("why"),
                        "questions": t.get("relevant_to", []), "copy": "free copy found" if res.get("available") else "needs a library copy",
                        "status": "QUEUED FOR EXPERT TRANSLATION"})
                    n_tr += 1
                entry["translation"] = "queued"
            elif not rec.get("text") and not any(o["record"] == rec["id"] for o in self.state["outbox"]):
                self.state["outbox"].append({"record": rec["id"], "citation": citation(rec), "reason": t.get("why"),
                                             "priority": t.get("priority"), "status": "NEEDED"})
                n_req += 1
            self.state["library"][rec["id"]] = entry
        self.progress("Librarian", f"{n_free} full texts fetched, {n_req} papers with no free copy (see how to get "
                                   f"them in the Library tab), {n_tr} non-English papers queued for expert translation")

    # ---------- how to get a paper with no free copy: the real routes; the client chooses and sends ----------
    def routes(self, record_id):
        """The ways this paper can actually be obtained, ready to use. Nothing is sent from here.
        publisher: the DOI link (the publisher's page shows subscription access or a pay-per-view price);
        library:   an OpenURL for the client's library link resolver, if its base URL is set (settings resolver_url);
        ill:       the fields interlibrary-loan and document-delivery forms ask for (e.g. the British Library's
                   or Subito's): article title, authors, journal, ISSN, year, volume, issue, pages, DOI, PMID;
        author:    a draft e-mail to an author whose address is printed in the paper's record."""
        r = self.state["records"][record_id]
        out = {"publisher": f"https://doi.org/{r['doi']}" if r.get("doi") else None,
               "pubmed": f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/" if r.get("pmid") else None,
               "library": self.openurl(r) if self.settings.get("resolver_url") else None,
               "ill": self.ill_text([record_id]), "author": None}
        if r.get("emails"):
            a = r["emails"][0]
            subject = f"Request for a copy of your article: {r.get('title', '')[:150]}"
            body = (f"Dear {a['name'] or 'Dr'},\n\nI am reviewing the published evidence on {self.drug} and would be "
                    f"grateful for a copy of your article for private research use:\n\n{citation(r)}\n\n"
                    "Thank you very much.\n\nKind regards,\n")
            out["author"] = {"to": a["email"], "name": a["name"], "subject": subject, "body": body,
                             "mailto": f"mailto:{a['email']}?" + urllib.parse.urlencode({"subject": subject, "body": body},
                                                                                       quote_via=urllib.parse.quote)}
        return out

    def openurl(self, r):
        """OpenURL 1.0 (Z39.88-2004) link to the client's library resolver: it shows the library's own access to the
        article, or its document-request form already filled in."""
        spage = str(r.get("pages") or "").split("-")[0]
        kv = {"url_ver": "Z39.88-2004", "ctx_ver": "Z39.88-2004", "rft_val_fmt": "info:ofi/fmt:kev:mtx:journal",
              "rft.genre": "article", "rft.atitle": r.get("title"), "rft.jtitle": r.get("journal"), "rft.date": r.get("year"),
              "rft.volume": r.get("volume"), "rft.issue": r.get("issue"), "rft.spage": spage, "rft.pages": r.get("pages"),
              "rft.issn": r.get("issn"), "rft.au": (r.get("authors") or "").split(",")[0]}
        pairs = [(k, v) for k, v in kv.items() if v]
        pairs += [("rft_id", f"info:doi/{r['doi']}")] if r.get("doi") else []
        pairs += [("rft_id", f"info:pmid/{r['pmid']}")] if r.get("pmid") else []
        base = self.settings["resolver_url"]
        return base + ("&" if "?" in base else "?") + urllib.parse.urlencode(pairs)

    ILL_FIELDS = ["Article title", "Authors", "Journal", "ISSN", "Year", "Volume", "Issue", "Pages", "DOI", "PMID",
                  "Language", "Why needed", "Status"]

    def ill_rows(self, ids=None):
        """One row per paper with the fields document-delivery forms ask for (for a CSV or a bulk order)."""
        S = self.state
        items = [o for o in S["outbox"] if (o["record"] in ids if ids else o["status"].startswith(("NEEDED", "REQUESTED")))]
        rows = []
        for o in items:
            r = S["records"][o["record"]]
            rows.append(dict(zip(self.ILL_FIELDS, [r.get("title"), r.get("authors"), r.get("journal"), r.get("issn"),
                                                   r.get("year"), r.get("volume"), r.get("issue"), r.get("pages"),
                                                   r.get("doi"), r.get("pmid"), lang_name(r.get("language")),
                                                   o.get("reason"), o["status"]])))
        return rows

    def ill_csv(self, ids=None):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=self.ILL_FIELDS)
        w.writeheader()
        w.writerows(self.ill_rows(ids))
        return buf.getvalue()

    def ill_text(self, ids=None):
        """The same fields as text, to paste into a library's request form or e-mail."""
        out = []
        for k, row in enumerate(self.ill_rows(ids), 1):
            out.append(f"{k}. " + "\n   ".join(f"{f}: {row[f]}" for f in self.ILL_FIELDS[:-1] if row.get(f)))
        return "\n\n".join(out)

    def mark_requested(self, record_id, route="other", note=""):
        """The client says they have requested the paper (and how). Nothing is sent by the app."""
        for o in self.state["outbox"]:
            if o["record"] == record_id:
                o["status"] = f"REQUESTED via {ROUTES.get(route, route)}" + (f" ({note})" if note else "")
                o["requested"], o["route"] = now(), route
        self.log("Librarian", "client marked as requested", {"record": record_id, "route": route})
        self.save()

    def mark_not_needed(self, record_id):
        for o in self.state["outbox"]:
            if o["record"] == record_id:
                o["status"], o["decided"] = "NOT NEEDED", now()
        self.log("Librarian", "client marked as not needed", record_id)
        self.save()

    def approve_request(self, record_id, approve=True):
        """Older name, kept for saved notebooks: approve = mark requested through the library; decline = not needed."""
        return self.mark_requested(record_id, "ill") if approve else self.mark_not_needed(record_id)

    def request_list(self, only_approved=False):
        """Text request list (see ill_text) for the papers still needed or requested."""
        return self.ill_text()

    def order_copy(self, record_id, price=None, approved_by=None):
        """PLUG-IN POINT for deployment: order a copy through a commercial document-delivery service (for example a
        publisher's pay-per-view API, or a supplier such as Reprints Desk or the British Library's On Demand
        service, under the client's own account and licence). Rules to keep when it is wired in:
          - a price at or below settings["spend_limit_per_paper"] may be ordered without asking;
          - above it, only with a named person's approval (approved_by), which is saved with the run;
          - the order, price and approver are logged, and the paper's status becomes "REQUESTED via ...".
        Not connected in this version: the client uses routes() and marks the paper requested themselves."""
        raise NotImplementedError("No document-delivery service is connected. Use routes() and mark_requested().")

    def add_document(self, record_id, pdf_bytes, expert_translation=False, reread=True):
        """A copy arrived (library loan or expert translation): read its text in, and re-read the paper."""
        rec = self.state["records"][record_id]
        text = pdf_text(pdf_bytes)
        if len(text.strip()) < 200:
            raise ValueError("no text layer found in that PDF (a scan needs OCR first)")
        rec["text"] = pick_passages(pdf_chunks(text), self.names, self.keywords(), self.settings["passage_chars"])
        if expert_translation:
            rec["expert_translated"] = True
            for q in self.state["translation_queue"]:
                if q["record"] == record_id:
                    q["status"] = "EXPERT TRANSLATION RECEIVED"
        for o in self.state["outbox"]:
            if o["record"] == record_id:
                o["status"] = "RECEIVED"
        self.state["inbox"][record_id] = {"time": now(), "expert_translation": expert_translation, "chars": len(rec["text"])}
        self.log("Librarian", "document received", self.state["inbox"][record_id])
        if reread:
            for fid in [k for k, f in self.state["ledger"].items() if f["paper"] == record_id]:
                del self.state["ledger"][fid]
            if record_id in self.state["read"]:
                self.state["read"].remove(record_id)
            self.read([record_id]); self.check(); self.brief()
        self.save()

    # ---------- 4. Reader ----------
    def reader_prompt(self, rec, qlist, keys, chars=None):
        return f"""Read this paper and record ONLY facts that answer these questions about {self.drug}:
{qlist}
Use only the text below; no outside knowledge. If it answers none of them, return []. Never record what the
paper does NOT report: leave it out.
PAPER: {rec['title']} ({rec['year']})
{self.source_text(rec)[:chars or self.settings['passage_chars']]}
Return a JSON list (max 5 facts):
[{{"question": one of {keys}, "fact": "one sentence", "study_type": one of {STUDY_TYPES},
  "species": "human|animal|in vitro", "population": "...", "n": number of people, animals or samples studied, or null,
  "controlled": true if the study compared against a control, placebo or comparison group, else false,
  "route": "... or null", "dose_text": "the dose exactly as written, or null",
  "dose_mg_per_day_min": lowest total mg per day (convert g or µg to mg), or null if unclear, single-dose, per kg or not a mass unit (IU, units, mL),
  "dose_mg_per_day_max": highest total mg per day (same as min if one dose level),
  "first_hand": true if this paper's own study, false if it reports another study's result (e.g. a review),
  "quote": "one sentence copied word for word from the paper that supports the fact"}}]"""

    def facts_from(self, rec, got, question_key=None, id_prefix=""):
        out = []
        for f in got if isinstance(got, list) else []:
            if not isinstance(f, dict) or not f.get("fact"):
                continue
            key = question_key or (f.get("question") if f.get("question") in self.questions else None)
            if NOT_A_FACT.search(str(f["fact"])):
                continue                                     # "the paper does not report X" is not evidence
            if not key or not self.in_window(rec, key):
                continue                                     # not a question, or outside the years it asks about
            n_sub, st = to_num(f.get("n")), str(f.get("study_type") or "other").lower()
            species = str(f.get("species") or "").lower().strip() or None
            if st == "in vitro study" or (species and ("vitro" in species or "cell" in species)):
                species = "in vitro"                          # a lab study is never counted as an animal study
            elif st == "animal study" and species not in ("animal",):
                species = "animal"
            fact = {"paper": rec["id"], "question": key, "fact": str(f["fact"])[:300],
                    "study_type": st if st in STUDY_TYPES else "other",
                    "species": species, "population": f.get("population"),
                    "n": int(n_sub) if n_sub and n_sub == int(n_sub) else None, "route": f.get("route"),
                    "controlled": f.get("controlled") is True or st in CONTROLLED,
                    "dose": f.get("dose_text"), "dose_mg_per_day": to_num(f.get("dose_mg_per_day_min")),
                    "dose_mg_per_day_max": to_num(f.get("dose_mg_per_day_max")) or to_num(f.get("dose_mg_per_day_min")),
                    "first_hand": f.get("first_hand") is not False, "quote": f.get("quote"),
                    "read_from": reading_level(rec), "read_by": self.llm.current, "status": "unchecked",
                    "issues": [], "added": now()}
            out.append(fact)
        for k, fact in enumerate(out, 1):
            self.state["ledger"][f"{rec['id']}#{id_prefix}{k}"] = fact
        return out

    def read(self, ids=None):
        s = self.settings
        queue = ids or [i for i in self.to_read_list() if i not in self.state["read"]]
        held = [i for i in queue if not self.may_read(self.state["records"][i])]
        queue = [i for i in queue if i not in held and self.source_text(self.state["records"][i])]
        if not ids and s["read_cap"]:
            queue = queue[: s["read_cap"]]
        if held:
            self.log("Reader", "translation rule: not read", held)
        self.progress("Reader", f"Reading {len(queue)} papers, one per request ({len(held)} non-English held back "
                                "until an expert translation arrives)")
        qlist = self.qlist()
        keys = list(self.questions)

        def one(rid, chars=None, seconds=240):
            rec = self.state["records"][rid]
            return self.llm.json(self.reader_prompt(rec, qlist, keys, chars), label=f"read {rec['year']}",
                                 agent="Reader", max_seconds=seconds)

        results = net.parallel(one, queue, deadline_s=self.slow(60 + 240 * max(1, len(queue)) / s["model_workers"]),
                               workers=s["model_workers"])
        failed = [rid for rid, got in zip(queue, results) if got is None]
        if failed:
            # The model service timed out or was busy (each request already tried both models with back-off).
            # Second pass: one at a time, with a shorter extract, so a slow request is less likely to time out.
            self.progress("Reader", f"{plural(len(failed), 'paper')} got no answer from the model service; trying "
                                    "again one at a time with a shorter extract")
            again = net.parallel(lambda rid: one(rid, s["passage_chars"] // 2, 300), failed,
                                 deadline_s=self.slow(60 + 300 * len(failed)), workers=1)
            retried = dict(zip(failed, again))
            results = [retried.get(rid, got) if got is None else got for rid, got in zip(queue, results)]
        fails = self.state.setdefault("read_failed", {})
        total = 0
        for rid, got in zip(queue, results):
            if got is None:                                   # left unread, so a re-run retries it; listed in the report
                fails[rid] = {"time": now(), "reason": "the model service didn't answer (tried twice, both models)"}
                continue
            fails.pop(rid, None)
            total += len(self.facts_from(self.state["records"][rid], got))
            self.state["read"].append(rid)
        n_ok = sum(r is not None for r in results)
        self.progress("Reader", f"{total} facts recorded from {plural(n_ok, 'paper')}"
                      + (f"; {plural(len(queue) - n_ok, 'paper')} still unread (see the Run report)" if n_ok < len(queue) else ""))

    def unread(self):
        """Every paper triage marked worth reading that the Reader has not read, with the reason: no text to read
        (title only), waiting for an expert translation, or the model service failed. For the Run report."""
        S, out = self.state, []
        for rid in self.to_read_list():
            if rid in S["read"]:
                continue
            rec = S["records"][rid]
            if rid in S.get("read_failed", {}):
                why = S["read_failed"][rid]["reason"] + "; running the stages again retries it"
            elif not self.may_read(rec):
                why = f"{lang_name(rec.get('language'))}: waiting for an expert translation"
            elif not self.source_text(rec):
                why = "title only: no abstract on record and no free full text (see How to get it)"
            else:
                why = "not read yet (the run was capped or stopped)"
            out.append({"id": rid, "year": rec.get("year"), "title": rec.get("title"), "why": why})
        return out

    # ---------- 5. Sceptic ----------
    def code_check(self, fact):
        rec = self.state["records"][fact["paper"]]
        src = self.source_text(rec)
        fact["issues"] = [i for i in fact["issues"] if i[0] != "code"]
        fact["overlap"] = overlap(fact.get("quote") or "", src)
        if fact["overlap"] < self.settings["overlap_threshold"]:
            fact["issues"].append(("code", f"quote not found in the paper ({fact['overlap']:.0%} word overlap)", "reject"))
        if numbers(fact.get("dose")) and not numbers(fact["dose"]) <= numbers(src):
            fact["issues"].append(("code", "dose numbers not found in the paper", "major"))
        fact["mgday_ok"] = dose_arithmetic_ok(fact)
        if fact["mgday_ok"] is False:
            mg = fact["dose_mg_per_day_max"] or fact["dose_mg_per_day"]
            fact["issues"].append(("code", f"dose arithmetic: {mg:g} mg/day does not follow from '{fact.get('dose')}'", "major"))
        fact["secondary"] = is_second_hand(rec, fact)
        if fact["secondary"]:
            fact["issues"].append(("code", "second-hand: reported from another study, check the original", "minor"))
        allowed = self.allowed_species(fact["question"]) if fact["question"] in self.questions else {"human"}
        if fact.get("species") and fact["species"] not in allowed:
            fact["issues"].append(("code", f"{fact['species']} data: outside the confirmed scope "
                                           f"({' and '.join(sorted(allowed))} only)", "scope"))
        sts = (self.questions.get(fact["question"], {}).get("scope") or {}).get("study_types")
        if sts and fact["study_type"] not in sts and fact["study_type"] != "other":
            fact["issues"].append(("code", f"{fact['study_type']}: outside the confirmed study types", "scope"))

    def set_status(self, fact):
        sev = [i[2] for i in fact["issues"]]
        fact["status"] = ("rejected" if "reject" in sev else "out of scope" if "scope" in sev else
                          "challenged" if "major" in sev else "verified")
        fact["major_issues"] = [i[1] for i in fact["issues"] if i[2] in ("major", "reject")]

    def check(self):
        L = self.state["ledger"]
        for f in L.values():
            self.code_check(f)
        ok = {fid: f for fid, f in L.items() if not any(i[2] in ("reject", "scope") for i in f["issues"])}
        labels = {f"F{k}": fid for k, fid in enumerate(sorted(ok, key=lambda i: ok[i]["question"]), 1)}
        # Batches of facts (grouped by question, so duplicates and conflicts sit side by side), in parallel
        labs = list(labels)
        size = self.settings["sceptic_batch"]
        batches = [labs[i:i + size] for i in range(0, len(labs), size)]

        def one(batch):
            listing = "\n".join(f"{lab} | {ok[labels[lab]]['question']} | {self.state['records'][ok[labels[lab]]['paper']]['year']} | "
                                f"{ok[labels[lab]]['species']} | {ok[labels[lab]]['study_type']} | n={ok[labels[lab]]['n']} | "
                                f"{ok[labels[lab]]['fact']} | dose: {ok[labels[lab]].get('dose')} | "
                                f"mg/day: {ok[labels[lab]].get('dose_mg_per_day_max')}" for lab in batch)
            return self.llm.json(f"""You are the Sceptic reviewing an evidence ledger about {self.drug}. Look across ALL facts for problems
code can't see. Each question's confirmed scope:
{self.qlist()}
Allowed issue codes only: {list(ISSUES)}. "not_about_drug" includes papers where the compound is only a
lab reagent, research tool or a different substance. Use duplicate_of / conflicts_with with the other fact's label.
Use heterogeneous (with the other fact's label) when results differ because of region, period, population, dose or
method (e.g. per prescription vs per person-year), and say which in "why".
FACTS:
{listing or "(none)"}
Return a JSON list (only facts with a problem): [{{"f": "F1", "code": "duplicate_of", "other": "F3 or null", "why": "max 20 words"}}]""",
                                 label="sceptic review", agent="Sceptic")

        got = [a for res in net.parallel(one, batches, deadline_s=self.slow(120 + 120 * len(batches)), workers=self.settings["model_workers"])
               if isinstance(res, list) for a in res]
        n_issues = 0
        for a in got:
            if not isinstance(a, dict) or a.get("f") not in labels or a.get("code") not in ISSUES:
                continue
            f = L[labels[a["f"]]]
            if a["code"] == "animal_not_human" and "animal" in self.allowed_species(f["question"]):
                continue                                     # the client's scope includes animal studies
            other = labels.get(str(a.get("other") or ""))
            f["issues"] = [i for i in f["issues"] if not (i[0] == "sceptic" and i[1].startswith(a["code"]))]
            f["issues"].append(("sceptic", f"{a['code']}{':' + other if other else ''}: {str(a.get('why') or '')[:150]}",
                                ISSUES[a["code"]]))
            n_issues += 1
        for f in L.values():
            self.set_status(f)
        # Self-test: a planted fake quote must fail the same overlap check
        fake = f"Three patients receiving {self.drug} 1200 mg daily died of acute hepatic failure within six weeks."
        best = max([overlap(fake, self.source_text(self.state["records"][r])) for r in self.state["read"]] or [0.0])
        self.meta["fake_quote_test"] = {"quote": fake, "best_overlap": best, "rejected": best < self.settings["overlap_threshold"]}
        c = {s: sum(f["status"] == s for f in L.values()) for s in ("verified", "challenged", "rejected")}
        self.progress("Sceptic", f"{c['verified']} verified, {c['challenged']} challenged, {c['rejected']} rejected "
                                 f"({n_issues} issues raised by the Sceptic agent); planted fake quote scored {best:.0%}")

    # ---------- 6. Briefing ----------
    def evidence_level(self, f):
        """A general evidence hierarchy, the same for every population: 4 controlled study, 3 uncontrolled study
        (clinical, pharmacokinetic, observational, animal or lab study without a control group), 2 case report or
        series, 1 review, second-hand or other."""
        if f.get("secondary") or f["study_type"] in ("review", "other"):
            return 1
        if f["study_type"] == "case report or series":
            return 2
        return 4 if f.get("controlled") or f["study_type"] in CONTROLLED else 3

    LEVELS = ["low", "moderate", "high"]

    def confidence_detail(self, facts, key=None):
        """Confidence from stated criteria, GRADE-style, for whatever population the client confirmed (people,
        animals, lab studies). Only verified facts about studies inside that scope count. Returns
        (level, criteria): each criterion is {"name", "status": met|unmet|unknown|n/a, "detail"}.
        Starting point: 'high' with a controlled study, 'moderate' with two or more independent studies (not case
        reports), else 'low'.
        Then one level down for each criterion that is unmet: sample size, consistency, directness, full text.
        'Unknown' (e.g. a size the abstract doesn't report) is shown but never counts against the evidence."""
        allowed = self.allowed_species(key) if key in self.questions else ALLOWED_SPECIES["any"]
        inscope = [f for f in facts if f["status"] in ("verified", "challenged")
                   and (f.get("species") or "human") in allowed]
        good = [f for f in inscope if f["status"] == "verified"]
        first = [f for f in good if not f.get("secondary")]
        papers = {f["paper"] for f in first}
        crit = []

        def add(name, status, detail):
            crit.append({"name": name, "status": status, "detail": detail})

        controlled = [f for f in first if self.evidence_level(f) == 4]
        add("Study design", "met" if controlled else "unmet",
            plural(len({f['paper'] for f in controlled}), "controlled study", "controlled studies") if controlled else
            ("best evidence: " + (["", "reviews or second-hand", "case reports", "uncontrolled studies"][max(self.evidence_level(f) for f in good)]
                                   if good else "none verified")))
        add("Independent studies", "met" if len(papers) >= 2 else "unmet", plural(len(papers), "paper") + " with first-hand, verified results")
        # Sample size: population-appropriate thresholds; a size the paper doesn't report is unknown, not a failure
        sizes = self.settings["min_n"]
        judged = [f for f in (controlled or first) if sizes.get(f.get("species") or "human")]
        known = [f for f in judged if f.get("n")]
        if not judged:
            add("Sample size", "n/a", "no size threshold for lab studies")
        elif not known:
            add("Sample size", "unknown", "not reported in what was read")
        else:
            ok = [f for f in known if f["n"] >= sizes[f.get("species") or "human"]]
            add("Sample size", "met" if ok else "unmet",
                f"largest: n={max(f['n'] for f in known)} (threshold " +
                ", ".join(f"{sp} {sizes[sp]}" for sp in sorted({f.get('species') or 'human' for f in known})) + ")")
        conflicts = [f for f in inscope if any(str(i[1]).startswith("conflicts_with") for i in f["issues"])]
        hetero = [f for f in inscope if any(str(i[1]).startswith("heterogeneous") for i in f["issues"])]
        # rates compared across independent first-hand studies only: one value per paper, never a range inside one
        # fact, and never a review's restatement of other studies
        sp = spread([(f["paper"], f"{f.get('fact') or ''} {f.get('dose') or ''}") for f in first])
        wide = sp and sp.get("ratio") and sp["ratio"] >= self.settings["consistency_ratio"]
        notes = []
        if conflicts:
            notes.append(f"{len(conflicts)} conflicting fact(s)")
        if wide:
            src = lambda rid: short_cite(self.state["records"].get(rid, {}))
            notes.append(f"comparable rates differ about {sp['ratio']:,.0f}-fold between studies ({sp['kind']}): "
                         f"{src(sp['low_source'])} '{sp['low'][:50]}' vs {src(sp['high_source'])} '{sp['high'][:50]}'")
        if sp and len(sp["kinds"]) > 1:
            notes.append("rates counted in different ways (" + ", ".join(sp["kinds"]) + "), not directly comparable")
        if hetero:
            notes.append(f"the Sceptic noted differences in region, period or method for {len(hetero)} fact(s)")
        if len(papers) < 2:
            add("Consistency", "unknown", "only one study" + (": " + "; ".join(notes) if notes else ""))
        else:
            add("Consistency", "unmet" if conflicts or wide else "met", "; ".join(notes) or "no conflicts or wide spread found")
        second = [f for f in good if f.get("secondary")]
        add("Directness", "unmet" if good and len(second) * 2 > len(good) else ("met" if first else "unknown"),
            f"{len(second)} of {len(good)} verified fact(s) second-hand" if good else "no verified facts")
        full = [f for f in first if f["read_from"] not in ("abstract only", "title only")]
        full_any = {f["paper"] for f in good if f["read_from"] not in ("abstract only", "title only")}
        extra = len(full_any - {f["paper"] for f in full})
        add("Read in full", "met" if full else ("unmet" if first else "unknown"),
            f"{len({f['paper'] for f in full})} of {len(papers)} first-hand stud{'y' if len(papers) == 1 else 'ies'} "
            "read beyond the abstract" + (f" ({plural(extra, 'more paper')} read in full, but only for second-hand "
                                          "facts: reviews or a case report's background)" if extra else ""))
        if not first:
            return "low", crit
        solid = {f["paper"] for f in first if self.evidence_level(f) >= 3}       # studies, not case reports
        level = 2 if controlled else 1 if len(solid) >= 2 else 0
        level -= sum(c["status"] == "unmet" for c in crit if c["name"] in ("Sample size", "Consistency", "Directness", "Read in full"))
        return self.LEVELS[max(0, level)], crit

    def confidence(self, model_conf, facts, key=None):
        """The level only (see confidence_detail). The model's own opinion is kept for the record, not used."""
        return self.confidence_detail(facts, key)[0]

    def gaps(self, key):
        S = self.state
        tq = [t for t in S["translation_queue"] if t["status"].startswith("QUEUED") and (key in t["questions"] or not t["questions"])]
        req = [o for o in S["outbox"] if o["status"].startswith(("NEEDED", "REQUESTED")) and key in S["triage"].get(o["record"], {}).get("relevant_to", [])]
        unread = [i for i, t in S["triage"].items() if key in t.get("relevant_to", []) and t.get("priority") == "high"
                  and i not in S["read"] and self.may_read(S["records"][i])]
        out = []
        w = self.questions[key].get("window")
        if w:
            years = sorted(int(S["records"][f["paper"]]["year"]) for f in S["ledger"].values()
                           if f["question"] == key and f["status"] in ("verified", "challenged")
                           and str(S["records"][f["paper"]].get("year", "")).isdigit())
            lo, hi = w[0], min(w[1], YEAR_NOW)
            if not years:
                out.append(f"the question asks about {lo}-{hi} ({w[2]}), and no checked evidence from those years yet")
            else:
                empty = [d for d in range(lo // 10 * 10, hi + 1, 10) if not any(d <= y <= d + 9 for y in years)]
                if years[0] - lo > 10 or empty:
                    out.append(f"the question asks about {lo}-{hi} ({w[2]}), but the checked evidence covers "
                               f"{years[0]}-{years[-1]}" + (f"; nothing yet from the {', '.join(f'{d}s' for d in empty)}" if empty else ""))
        if tq:
            out.append(f"{len(tq)} relevant non-English paper(s) awaiting expert translation (" +
                       ", ".join(f"{S['records'][t['record']]['year']} {t['language']}" for t in tq[:4]) + ")")
        if req:
            out.append(f"{len(req)} paper(s) with no free copy not yet received (Library tab: how to get them)")
        if unread:
            out.append(f"{len(unread)} high-priority paper(s) not read yet")
        return out

    def allowed_numbers(self, facts, q=None):
        """Every number a briefing may state: those in the facts (text, dose as written, quote, population, n, the
        checked mg/day) and their papers' years, plus the years the question and its window name."""
        out = set()
        for f in facts:
            out |= numbers(" ".join(str(f.get(k) or "") for k in ("fact", "dose", "quote", "population", "n")))
            if f.get("mgday_ok") is not False:
                out |= numbers(" ".join(f"{x:g}" for x in (f.get("dose_mg_per_day"), f.get("dose_mg_per_day_max")) if x))
            out |= numbers(self.state["records"].get(f["paper"], {}).get("year"))
        if q:
            out |= numbers(q["text"]) | numbers(" ".join(str(x) for x in (q.get("window") or [])[:2]))
        return out | {str(YEAR_NOW)}

    def unsupported(self, got, labels, facts, allowed):
        """Numbers in a briefing answer (or in a point, beyond its own fact's numbers) that no verified fact gives."""
        bad = numbers(got.get("answer")) - allowed
        for p in got.get("points") or []:
            if isinstance(p, dict) and p.get("f") in labels:
                bad |= numbers(p.get("sentence")) - allowed - self.allowed_numbers([facts[labels[p["f"]]]])
        return bad

    def pick_facts(self, facts, k):
        """At most k facts for one briefing request: strongest first (verified, first-hand, human), taking turns over
        the decades so a long time span stays represented."""
        if len(facts) <= k:
            return facts
        rank = lambda f: (f["status"] != "verified", bool(f.get("secondary")), f.get("species") != "human", -(f.get("n") or 0))
        by_dec = {}
        for fid in sorted(facts, key=lambda i: rank(facts[i])):
            y = str(self.state["records"][facts[fid]["paper"]].get("year", ""))
            by_dec.setdefault(y[:3] if y.isdigit() else "", []).append(fid)
        out, queues = [], list(by_dec.values())
        while queues and len(out) < k:
            for qu in list(queues):
                if len(out) < k:
                    out.append(qu.pop(0))
                if not qu:
                    queues.remove(qu)
        return {fid: facts[fid] for fid in out}

    def brief(self):
        L = self.state["ledger"]
        if self.state.get("briefing"):
            self.state["history"].append(self.state["briefing"])
        answers = {}

        def one(key):
            q = self.questions[key]
            facts = {fid: f for fid, f in L.items() if f["question"] == key and f["status"] in ("verified", "challenged")}
            all_facts = list(facts.values())
            facts = self.pick_facts(facts, self.settings["brief_max_facts"])
            w = q.get("window")
            labels = {f"F{k}": fid for k, fid in enumerate(facts, 1)}
            listing = "\n".join(f"{lab} [{facts[fid]['status']}{', second-hand' if facts[fid].get('secondary') else ''}] "
                                f"{self.state['records'][facts[fid]['paper']]['year']} {facts[fid]['study_type']}, "
                                f"{facts[fid]['species']}, n={facts[fid]['n']}: {facts[fid]['fact']}" for lab, fid in labels.items())
            prompt = f"""Today's date is {today()}. Write the answer to this question about {self.drug} using ONLY the facts below.
QUESTION: {q['text']}
CONFIRMED SCOPE: {scope_text(q)}
{f"TIME WINDOW: {w[0]}-{min(w[1], YEAR_NOW)}. Say which years the facts actually cover." if w else ""}
FACTS (challenged ones are disputed; say so if you use them):
{listing or "(no facts yet)"}
Every number you write must appear in a VERIFIED fact above, exactly as given there (no conversions, sums or ranges
built from several facts).
Return JSON: {{"answer": "2-3 sentences, plain language", "points": [{{"f": "F1", "sentence": "max 30 words"}}] (max 6, spread over the years if you can),
"confidence": "high|moderate|low", "caveat": "one sentence"}}"""
            allowed = self.allowed_numbers([f for f in facts.values() if f["status"] == "verified"], q)
            got, removed, failed, first = None, [], False, {}
            for attempt in range(2):                      # the numbers check; one retry naming the offending numbers
                got = self.llm.json(prompt, label=f"brief {key}" + (" (retry: numbers)" if attempt else ""),
                                    agent="Briefing", max_seconds=300) if facts else None
                if facts and got is None:
                    failed = attempt == 0                 # no model answered (busy) or no usable JSON
                    got = first if attempt else {}        # a failed retry keeps the first answer (checked below)
                    break
                got = first = got if isinstance(got, dict) else {}
                bad = self.unsupported(got, labels, facts, allowed)
                if not bad or not facts:
                    break
                prompt += (f"\nYOUR PREVIOUS ANSWER used numbers that are not in the verified facts: {', '.join(sorted(bad))}. "
                           "Write it again using only numbers that appear in the verified facts.")
            pts = []
            for p in got.get("points") or []:
                if isinstance(p, dict) and p.get("f") in labels:
                    text = str(p.get("sentence") or "")[:250]
                    own = allowed | self.allowed_numbers([facts[labels[p["f"]]]], q)
                    if numbers(text) - own:                 # a point may only use its own fact's numbers
                        removed.append(text)
                    else:
                        pts.append({"fact": labels[p["f"]], "text": text})
            pts = pts[:6]
            got = got if isinstance(got, dict) else {}
            answer = str(got.get("answer") or ("No checked evidence answers this yet." if not facts else
                                               "The briefing couldn't be written because the model service was busy. "
                                               "Use 'Retry briefing': it reuses the checked evidence below."))
            kept = []
            for sent in re.split(r"(?<=[.!?])\s+", answer.strip()):
                (removed if numbers(sent) - allowed else kept).append(sent)
            answer = " ".join(kept) or "See the checked facts below: the written summary used numbers that are not in them."
            conf, crit = self.confidence_detail(all_facts, key)
            size_text = size_summary([f for f in all_facts if f["status"] == "verified" and not f.get("secondary")
                                      and (f.get("species") or "human") in self.allowed_species(key)])
            return key, {"question": q["text"], "answer": answer, "points": pts, "caveat": str(got.get("caveat") or ""),
                         "confidence": conf, "criteria": crit, "evidence_size": size_text,
                         "thresholds": {k: v for k, v in self.settings["min_n"].items() if v}, "model_confidence": got.get("confidence"),
                         "scope": scope_text(q), "removed_for_numbers": removed, "failed": failed,
                         "fact_ids": list(facts), "gaps": self.gaps(key)}

        for res in net.parallel(one, list(self.questions), deadline_s=self.slow(400), workers=self.settings["model_workers"]):
            if res:
                answers[res[0]] = res[1]
        self.state["briefing"] = {"time": now(), "model": self.llm.current, "answers": answers}
        self.progress("Briefing", f"Briefing written for {len(answers)} question(s)")

    def retry_brief(self):
        """Write the briefing again from the ledger as it stands: no searching, reading or checking."""
        self.brief()
        self.save()

    # ---------- the Investigator ----------
    def gather_context(self, question, keywords, k_facts=40, k_papers=10):
        """The checked facts and papers most related to a question. Every checked fact is offered when there are at
        most k_facts of them (word matching alone misses 'i.v.' for 'intravenous'); beyond that, the best-matching
        ones. Each fact carries its route, dose as written, population, size and quote."""
        qw = set(words(question + " " + " ".join(keywords)))
        rank = lambda items, k: [(key, t) for s, key, t in sorted(((len(qw & set(words(t))), key, t) for key, t in items),
                                                                    reverse=True)[:k] if s > 0 or len(items) <= k]
        S = self.state
        fact_text = lambda f: (f"{f['fact']} | route: {f.get('route') or '?'} | dose as written: {f.get('dose') or '?'} | "
                               f"{f.get('species') or ''} {f.get('population') or ''} n={f.get('n') or '?'} | "
                               f"{S['records'][f['paper']]['year']} {S['records'][f['paper']]['title']} | "
                               f"quote: {f.get('quote') or ''}")
        facts = rank([(fid, fact_text(f)) for fid, f in S["ledger"].items() if f["status"] in ("verified", "challenged")],
                     k_facts)
        papers = rank([(rid, f"{r['year']} {r['title']} {r.get('authors', '')[:80]} {(r.get('abstract') or '')[:400]}")
                       for rid, r in S["records"].items() if self.may_read(r)], k_papers)
        labels = {f"F{i}": ("fact", fid, t) for i, (fid, t) in enumerate(facts, 1)}
        labels.update({f"R{i}": ("paper", rid, t) for i, (rid, t) in enumerate(papers, 1)})
        return labels

    def try_answer(self, question, labels):
        """One answer from the labelled items, or None if the model gave none. The answer counts ("ok") only if it
        cites items and every number in it is in what it cites (or is a year or count the question gives). A
        failed number check gets one retry that names the numbers; "why" says why an answer didn't count."""
        if not labels:
            return {"answer": "", "cites": [], "missing": "", "ok": False, "why": "no checked facts or papers yet"}
        listing = "\n".join(f"{lab}: {t[:700]}" + (f" [status: {self.state['ledger'][key]['status']}]" if kind == "fact" else "")
                            for lab, (kind, key, t) in labels.items())
        prompt = f"""Answer the client's question using ONLY the items below (F = checked facts with quotes,
R = papers: year, title, authors, abstract). If they don't answer it, say so.
QUESTION: {question}
ITEMS:
{listing}
Use only numbers that appear in the items you cite. Write counts in digits.
Return JSON: {{"answerable": true/false, "answer": "max 80 words", "cites": ["F1", "R3"], "missing": "what would be needed, one sentence"}}"""
        got, bad = None, set()
        for attempt in range(2):
            got = self.llm.json(prompt, label="investigator: answer", agent="Investigator")
            if not isinstance(got, dict):
                return None
            cites = [c for c in got.get("cites") or [] if c in labels]
            allowed = numbers(" ".join(labels[c][2] for c in cites)) | numbers(question)
            allowed |= self.allowed_numbers([self.state["ledger"][labels[c][1]] for c in cites if labels[c][0] == "fact"])
            allowed |= {str(i) for i in range(1, len({labels[c][1] for c in cites}) + 1)}   # "two studies"
            bad = numbers(got.get("answer")) - allowed
            if not (got.get("answerable") is True and cites and bad):
                break
            prompt += (f"\nYour last answer used numbers that are not in the items it cites: {', '.join(sorted(bad))}. "
                       "Answer again using only numbers that appear in the cited items.")
        missing = str(got.get("missing") or "").strip()
        if missing.lower() in ("none", "null", "n/a", "na", "-", "nothing"):
            missing = ""
        ans = str(got.get("answer") or "")
        answerable = got.get("answerable") is True or str(got.get("answerable")).lower() == "true"
        ok = answerable and bool(cites) and not bad
        why = ("" if ok else "the model said the checked evidence doesn't answer it" if not answerable else
               "the answer cited no sources" if not cites else
               f"the answer used numbers not found in its sources ({', '.join(sorted(bad))})")
        return {"answer": ans, "cites": cites, "missing": missing, "ok": ok, "why": why,
                "checks": {"has_citations": bool(cites), "numbers_in_sources": not bad}}

    def investigate(self, question, keywords, max_new):
        """Code searches Europe PMC with the names and the question's keywords; the model triages and reads."""
        steps, before = [], set(self.state["records"])
        terms = " OR ".join(f'"{k}"' if " " in k else k for k in keywords[:6])
        q = f"({names_query(self.names)})" + (f" AND ({terms})" if terms else "") + self.lang_filter()
        res = net.parallel(lambda yrs: epmc_search(q, yrs[0], yrs[1], 25), [(1800, 1994), (1995, YEAR_NOW)], deadline_s=40)
        for rr in res:
            for x in (rr or ([], None))[0]:
                self.add_record(x, f"investigator: {question[:50]}")
        new = [self.state["records"][i] for i in self.state["records"] if i not in before and self.names_drug(self.state["records"][i])]
        steps.append(f"searched Europe PMC: {len(new)} new paper(s) that name the compound")
        if not new:
            return steps, []
        batch = sorted(new, key=self.prefilter_score, reverse=True)[:10]
        listing = "\n".join(f"P{k} | {r['year']} | {lang_name(r.get('language'))} | {r['title'][:150]} | "
                            f"{(r.get('abstract') or '(no abstract)')[:300]}" for k, r in enumerate(batch, 1))
        got = self.llm.json(f"""Which of these papers could help answer: {question}
{listing}
Return a JSON list: [{{"p": "P1", "useful": true, "why": "max 12 words"}}]""", label="investigator: triage", agent="Investigator")
        idx = [int(str(a["p"]).upper().lstrip("P")) - 1 for a in (got if isinstance(got, list) else [])
               if isinstance(a, dict) and a.get("useful") and str(a.get("p", "")).upper().lstrip("P").isdigit()]
        useful = [batch[i] for i in idx if 0 <= i < len(batch)] if got is not None else batch[:max_new]
        steps.append(f"triaged {len(batch)}: {len(useful)} look useful")
        qkey = "ask"
        read = []
        for rec in useful[:max_new]:
            rid = rec["id"]
            self.state["triage"].setdefault(rid, {"priority": "high", "relevant_to": [], "read_deeper": True,
                                                   "why": f"for: {question[:60]}", "by": "Investigator", "sampled": False})
            self.fetch_text(rec)
            if not self.may_read(rec):
                if not any(t["record"] == rid for t in self.state["translation_queue"]):
                    self.state["translation_queue"].append({"record": rid, "language": lang_name(rec.get("language")),
                                                            "citation": citation(rec), "gist (machine, triage only)": None,
                                                            "why": f"for: {question[:80]}", "questions": [],
                                                            "copy": "needs a library copy", "status": "QUEUED FOR EXPERT TRANSLATION"})
                steps.append(f"{rec['year']} {lang_name(rec.get('language'))} paper queued for expert translation")
                continue
            if not self.source_text(rec):
                continue
            got = self.llm.json(self.reader_prompt(rec, f"- ask: {question}", ["ask"]), label=f"investigator: read {rec['year']}",
                                agent="Investigator", max_seconds=240)
            facts = self.facts_from(rec, got, question_key=qkey, id_prefix=f"ask{len(self.state['asks'])}-")
            for f in facts:
                self.code_check(f); self.set_status(f)
            if rid not in self.state["read"]:
                self.state["read"].append(rid)
            read.append(rid)
            steps.append(f"read {rec['year']} '{rec['title'][:60]}' ({reading_level(rec)}): "
                         f"{sum(f['status'] != 'rejected' for f in facts)} checked fact(s) added")
        return steps, read

    def ask(self, question, max_new=3, search=True, force=False):
        """Any question about the compound. Off-topic questions are refused before any search (force=True overrides)."""
        with self.lock:
            plan = self.llm.json(f"""A client asks about {self.drug} (also known as {", ".join(self.names[:6])}): "{question}"
Is it about {self.drug} as a drug or compound (clinical use, safety, dosing, pharmacokinetics, interactions, efficacy,
mechanism, special populations, history, regulation, or the papers about it)? Comparisons with other treatments are in
scope; unrelated topics are not. When unsure, say true. Then give search help.
Return JSON: {{"in_scope": true, "why": "max 15 words", "keywords": [up to 6 words or short phrases]}}""",
                                 label="investigator: plan", agent="Investigator")
            plan = plan if isinstance(plan, dict) else {}
            in_scope = plan.get("in_scope") if isinstance(plan.get("in_scope"), bool) else None
            by = "model"
            if in_scope is None:
                in_scope, by = code_on_topic(question, [self.drug] + self.names), "code"
            if not in_scope and not force:
                why = str(plan.get("why") or "")
                entry = {"time": now(), "question": question, "model": self.llm.current, "refused": True,
                         "steps": [f"scope guard ({by}): refused before any search"], "answer": None, "cites": [],
                         "missing": f"This question doesn't look like it is about {self.drug} or its evidence"
                                    + (f" ({why})" if why else "") + f". This service only answers questions about {self.drug}."}
                self.state["asks"].append(entry)
                self.log("Scope guard", "question refused", {"question": question, "by": by, "why": why})
                self.save()
                return entry
            keywords = short_terms(plan.get("keywords"), 6)
            steps = (["scope guard overridden by the client"] if force else []) + [f"keywords: {', '.join(keywords) or '(none)'}"]
            labels = self.gather_context(question, keywords)
            result = self.try_answer(question, labels)
            steps.append(f"checked what we already have: {sum(v[0] == 'fact' for v in labels.values())} facts, "
                         f"{sum(v[0] == 'paper' for v in labels.values())} papers -> " +
                         ("answered" if result and result["ok"] else
                          f"not answered ({result['why'] if result else 'the model service did not reply'})"))
            added = []
            if not (result and result["ok"]) and search:
                more, added = self.investigate(question, keywords or [w for w in words(question) if len(w) > 3][:5], max_new)
                steps += more
                labels = self.gather_context(question, keywords)
                result = self.try_answer(question, labels)
                steps.append("answered with the new evidence" if result and result["ok"] else "still not enough to answer")
            ok = bool(result and result["ok"])
            if ok:
                missing = ""
            elif result is None:
                missing = "The model service didn't reply in time. Ask again: nothing has to be re-run."
            else:
                missing = result.get("missing") or (f"Not answered: {result['why']}." + (
                    "" if search else " Tick 'Search for new papers' to let the Investigator look further."))
            entry = {"time": now(), "question": question, "model": self.llm.current, "steps": steps, "added_papers": added,
                     "answer": result["answer"] if ok else None, "missing": missing,
                     "cites": [(labels[c][0], labels[c][1]) for c in result["cites"]] if ok else [], "forced": force}
            self.state["asks"].append(entry)
            self.log("Investigator", "ask", {"question": question, "answered": ok, "papers_added": len(added)})
            self.save()
            return entry

    # ---------- numbers for the report ----------
    def summary(self):
        S = self.state
        recs = list(S["records"].values())
        pre = lambda r: str(r.get("year", "")).isdigit() and int(r["year"]) < 1995
        return {"papers": len(recs), "non_english": sum(not self.is_english(r) for r in recs),
                "non_english_before_1995": sum(not self.is_english(r) and pre(r) for r in recs),
                "triaged": len(S["triage"]), "worth_reading": sum(t.get("read_deeper") for t in S["triage"].values()),
                "off_target": sum(bool(t.get("off_target")) for t in S["triage"].values()),
                "outside_scope": sum(bool(t.get("outside_scope")) and not t.get("relevant_to") for t in S["triage"].values()),
                "read": len(S["read"]), "facts": len(S["ledger"]),
                **{s: sum(f["status"] == s for f in S["ledger"].values()) for s in ("verified", "challenged", "rejected")},
                "out_of_scope": sum(f["status"] == "out of scope" for f in S["ledger"].values()),
                "library_requests": len(S["outbox"]), "requested": sum(o["status"].startswith("REQUESTED") for o in S["outbox"]),
                "translation_queue": len(S["translation_queue"]), "not_read": len(self.unread()),
                "model_calls": len(S["calls"]),
                "models_used": sorted({c["model"] for c in S["calls"] if c["ok"]}),
                "minutes": round(sum((S["meta"].get("stage_seconds") or {}).values()) / 60, 1),
                "fake_quote_overlap": (S["meta"].get("fake_quote_test") or {}).get("best_overlap")}


def estimate(languages, chosen, n_questions, mode, triage_cap=None, read_cap=None, workers=None):
    """A rough forecast, before a run, of model requests and minutes for the client's choices.
    languages: detect_languages() rows; chosen: the codes ticked. The Scout keeps at most ~100 papers per language
    per sweep (English by decade, other languages up to 200 each) plus reference lists and gap filling; about 1 in 4
    papers is usually worth reading."""
    chosen = {lang_key(c) for c in chosen}
    pool = 0
    for l in languages:
        if lang_key(l["code"]) in chosen:
            n = l.get("records") or 0
            pool += min(n, 600) if l["code"] == "eng" else min(n, 200)
    triaged = min(pool, triage_cap) if triage_cap else pool
    english = sum(min(l.get("records") or 0, 600) for l in languages if l["code"] == "eng" and "eng" in chosen)
    to_read = max(1, round(min(english, triaged) * 0.25))
    to_read = min(to_read, read_cap) if read_cap else to_read
    s = dict(DEFAULTS, **MODE_SETTINGS.get(mode, {}))
    calls = 3 + -(-triaged // s["triage_batch"]) + to_read + -(-to_read * 3 // s["sceptic_batch"]) + n_questions
    minutes = calls * SECONDS_PER_CALL.get(mode, 10) / (workers or DEFAULTS["model_workers"]) / 60
    return {"papers": pool, "triaged": triaged, "read": to_read, "calls": calls, "minutes": max(1, round(minutes))}
