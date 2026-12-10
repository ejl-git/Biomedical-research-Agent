"""The run: Scout, Triage agent, Librarian, Reader, Sceptic and Briefing, then the Investigator for free questions.

One Run object holds one compound's evidence (state) and is saved as JSON. Code does the searching, filtering and
checking; the model gets small single tasks with short JSON replies, and every model step has a code fallback.
Network calls run in parallel with time limits. Nothing here asks for input or knows about any particular compound."""
import os
import re
import json
import time
import threading

from . import net
from .llm import LLM, now
from .text import (words, overlap, numbers, to_num, dose_arithmetic_ok, is_second_hand, STUDY_TYPES,
                   CONTROLLED)
from .sources import (epmc_search, epmc_references, epmc_enrich, epmc_fulltext_paragraphs, find_free_copy,
                      download_pdf, pdf_text, pdf_chunks, pick_passages, names_query, YEAR_NOW)
from .literature import literature_eras, lang_name
from .scope import code_on_topic, GENERIC_KEYWORDS, short_terms
from .render import citation, reading_level

STAGES = ["scout", "triage", "library", "read", "check", "brief"]
STAGE_LABELS = {"scout": "Scout: searching every era and language", "triage": "Triage agent: skimming titles and abstracts",
                "library": "Librarian: fetching free copies, drafting requests", "read": "Reader: reading papers",
                "check": "Sceptic: checking every fact", "brief": "Briefing: writing the cited answers"}
DEFAULTS = {"triage_cap": 40, "triage_batch": 10, "min_foreign": 8, "read_cap": 6, "page_size": 25,
            "passage_chars": 3500, "overlap_threshold": 0.70, "min_n_for_high": 20, "enrich_max": 30,
            "model_workers": 2, "contact_email": "", "max_language_queries": 12}
HUMAN_WORDS = ["patients", "patient", "volunteers", "subjects", "women", "men", "clinical", "children", "healthy"]
ISSUES = {"duplicate_of": "major", "conflicts_with": "major", "animal_not_human": "major", "per_kg_vs_total": "major",
          "not_about_drug": "major", "overstated": "major", "single_small_study": "minor", "dose_unclear": "minor"}


def run_name(drug):
    return re.sub(r"[^a-z0-9]+", "_", str(drug).strip().lower()).strip("_") or "compound"


class Run:
    def __init__(self, drug, names, languages, questions, mode, scope=None, settings=None, out_dir="runs",
                 llm=None, state=None):
        """drug: the compound; names: the names the client ticked; languages: ISO codes the client ticked;
        questions: from scope.check_questions; mode: 'dev' or 'final'."""
        self.settings = dict(DEFAULTS, **(settings or {}))
        self.mode = mode
        self.state = state or {
            "meta": {"drug": drug, "names": list(names), "languages": list(languages), "questions": list(questions),
                     "mode": mode, "scope": scope, "created": now(), "done": [], "errors": {}},
            "records": {}, "coverage": [], "triage": {}, "library": {}, "outbox": [], "translation_queue": [],
            "inbox": {}, "ledger": {}, "read": [], "briefing": None, "history": [], "trace": [], "calls": [], "asks": []}
        self.state["meta"]["mode"] = mode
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

    def names_drug(self, rec):
        text = (rec.get("title", "") + " " + rec.get("abstract", "")).lower()
        return any(n.lower() in text for n in self.names)

    def add_record(self, rec, found_via):
        lang = (rec.get("language") or "eng").lower()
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
        return "" if not langs else " AND (" + " OR ".join(f"LANG:{c}" for c in langs) + ")"

    def coverage_table(self):
        rows = {}
        for r in self.state["records"].values():
            key = (self.era_of(r), (r.get("language") or "eng").lower())
            rows[key] = rows.get(key, 0) + 1
        return {e[2]: {c: rows.get((e[2], c), 0) for c in self.meta["languages"]} for e in self.meta["eras"]}

    def scout(self):
        s, names = self.settings, self.names
        nq = names_query(names)
        if not self.meta.get("eras"):
            self.progress("Scout", "Working out the eras from the compound's own publication record")
            self.meta["eras"], self.meta["decade_counts"] = literature_eras(names)
        eras = self.meta["eras"]
        topic = " OR ".join(sorted({f'"{t}"' if " " in t else t for q in self.questions.values() for t in q["search_terms"]}))
        other = [c for c in self.meta["languages"] if c != "eng"][:s["max_language_queries"]]
        jobs = []
        for lo, hi, label in eras:
            hi = min(hi, YEAR_NOW)
            if "eng" in self.meta["languages"]:
                jobs.append((f"({nq}) AND ({topic}) AND LANG:eng" if topic else f"({nq}) AND LANG:eng", lo, hi, f"{label}, English, on-topic"))
            for c in other:
                jobs.append((f"({nq}) AND LANG:{c}", lo, hi, f"{label}, {lang_name(c)}"))
        self.progress("Scout", f"Sweep: {len(jobs)} searches ({len(eras)} eras x {len(other) + ('eng' in self.meta['languages'])} languages), in parallel")
        results = net.parallel(lambda j: epmc_search(j[0], j[1], j[2], s["page_size"]), jobs, deadline_s=90)
        sweep = []
        for (q, lo, hi, desc), res in zip(jobs, results):
            recs, hits = res if res else ([], None)
            kept = [r for r in (self.add_record(x, f"sweep: {desc}") for x in recs) if r]
            sweep.append({"search": desc, "hits": hits, "kept": len(kept)})
        self.meta["sweep"] = sweep
        self.progress("Scout", f"Sweep done: {len(self.state['records'])} papers in the pool")
        # Reference lists of the most-cited reviews: the classic way older papers turn up
        reviews = sorted([r for r in self.state["records"].values() if "Review" in str(r.get("pub_types"))
                          and r["id"].startswith("MED:")], key=lambda r: -int(r.get("cited_by") or 0))[:3]
        refs = net.parallel(lambda r: epmc_references(r["id"]), reviews, deadline_s=40)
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
        thin = [(e, c) for e in eras for c in self.meta["languages"] if cov[e[2]][c] < 3 and e[1] >= first]
        jobs = [(f"({nq}) AND LANG:{c}", e[0], min(e[1], YEAR_NOW), f"gap: {e[2]}, {lang_name(c)}") for e, c in thin][:24]
        before = len(self.state["records"])
        res = net.parallel(lambda j: epmc_search(j[0], j[1], j[2], s["page_size"]), jobs, deadline_s=60)
        for j, rr in zip(jobs, res):
            for x in (rr or ([], None))[0]:
                self.add_record(x, j[3])
        table_txt = "\n".join(f"{era}: " + ", ".join(f"{lang_name(c)} {n}" for c, n in row.items()) for era, row in self.coverage_table().items())
        got = self.llm.json(f"""You are a literature scout for the compound {self.drug} (names: {", ".join(names[:8])}).
Questions: {"; ".join(q["text"] for q in self.questions.values())}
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
            lang = str(g.get("language") or "").lower()
            q += f" AND LANG:{lang}" if lang in self.meta["languages"] else self.lang_filter()
            lo, hi = to_num(g.get("from_year")) or 1800, to_num(g.get("to_year")) or YEAR_NOW
            extra.append((q, int(lo), int(min(hi, YEAR_NOW)), f"scout agent: {terms or nm or 'names'}"))
        res = net.parallel(lambda j: epmc_search(j[0], j[1], j[2], s["page_size"]), extra, deadline_s=45)
        for j, rr in zip(extra, res):
            for x in (rr or ([], None))[0]:
                self.add_record(x, j[3])
        added = len(self.state["records"]) - before
        self.state["coverage"].append({"after": "gap filling", "table": self.coverage_table()})
        self.progress("Scout", f"Gap filling: {len(thin)} thin era/language cells, {len(extra)} agent searches, {added} papers added")
        # Papers seen only in reference lists have no abstract: look them up (in parallel, within a time limit)
        todo = sorted([r for r in self.state["records"].values() if not r.get("abstract") and not r.get("enrich_tried")
                       and any(n.lower() in r["title"].lower() for n in names)],
                      key=lambda r: r.get("year") or "9999")[:s["enrich_max"]]
        found = net.parallel(epmc_enrich, todo, deadline_s=45)
        for r in todo:
            r["enrich_tried"] = True
        self.progress("Scout", f"Abstracts found for {sum(bool(x) for x in found)} of {len(todo)} reference-list papers")
        self.off_target_profile()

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
                                      f"{len(sample)} sampled ({sum(not self.is_english(r) for r in sample)} non-English)")
        qlist = "\n".join(f"- {k}: {q['text']}" for k, q in self.questions.items())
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
  "off_target": false, "why": "max 15 words", "gist_en": "ONLY for non-English papers: one-sentence English gist, else null"}}]
priority high = likely contains human data answering a question.""", label="triage batch", agent="Triage agent")
            return got if isinstance(got, list) else None

        answers = net.parallel(one, batches, deadline_s=300, workers=s["model_workers"])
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
                         "gist_en": a.get("gist_en") if not self.is_english(r) else None, "by": "model"}
                t["sampled"] = True
                self.state["triage"][r["id"]] = t
        self.progress("Triage agent", f"Triaged {sum(len(b) for b in batches)} papers ({by_model} by the model, the rest "
                                      f"by keywords); {sum(t['read_deeper'] for t in self.state['triage'].values())} worth reading")

    def to_read_list(self):
        order = {"high": 0, "medium": 1, "low": 2}
        ids = [i for i, t in self.state["triage"].items() if t.get("read_deeper")]
        return sorted(ids, key=lambda i: (order.get(self.state["triage"][i]["priority"], 3), self.state["records"][i].get("year") or ""))

    # ---------- 3. Librarian ----------
    def fetch_text(self, rec):
        """Free legal full text for one paper (Europe PMC open access, else an Unpaywall PDF). Returns the route."""
        res = find_free_copy(rec, self.settings["contact_email"])
        if res["available"] and not rec.get("text"):
            paras = epmc_fulltext_paragraphs(rec["pmcid"]) if rec.get("pmcid") else []
            if not paras and res.get("pdf_url"):
                data = download_pdf(res["pdf_url"])
                paras = pdf_chunks(pdf_text(data)) if data else []
            if paras:
                rec["text"] = pick_passages(paras, self.names, self.keywords(), self.settings["passage_chars"])
        return res

    def library(self):
        ids = [i for i in self.to_read_list() if i not in self.state["library"]][: self.settings["read_cap"] * 2]
        recs = [self.state["records"][i] for i in ids]
        self.progress("Librarian", f"Looking for free legal copies of {len(recs)} papers (in parallel)")
        results = net.parallel(self.fetch_text, recs, deadline_s=120)
        n_free = n_req = n_tr = 0
        for rec, res in zip(recs, results):
            res = res or {"available": False, "route": None}
            t = self.state["triage"][rec["id"]]
            entry = {"route": res.get("route"), "url": res.get("url"), "text_from": reading_level(rec)}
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
                                             "priority": t.get("priority"), "status": "AWAITING YOUR APPROVAL"})
                n_req += 1
            self.state["library"][rec["id"]] = entry
        self.progress("Librarian", f"{n_free} full texts fetched, {n_req} library requests drafted (awaiting your "
                                   f"approval), {n_tr} non-English papers queued for expert translation")

    def approve_request(self, record_id, approve=True):
        for o in self.state["outbox"]:
            if o["record"] == record_id:
                o["status"] = "APPROVED: request sent to the library" if approve else "DECLINED"
                o["decided"] = now()
        self.log("Librarian", "request " + ("approved" if approve else "declined"), record_id)
        self.save()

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
    def reader_prompt(self, rec, qlist, keys):
        return f"""Read this paper and record ONLY facts that answer these questions about {self.drug}:
{qlist}
Use only the text below; no outside knowledge. If it answers none of them, return [].
PAPER: {rec['title']} ({rec['year']})
{self.source_text(rec)[:self.settings['passage_chars']]}
Return a JSON list (max 5 facts):
[{{"question": one of {keys}, "fact": "one sentence", "study_type": one of {STUDY_TYPES},
  "species": "human|animal|in vitro", "population": "...", "n": integer or null,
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
            if not key:
                continue
            n_sub, st = to_num(f.get("n")), str(f.get("study_type") or "other").lower()
            fact = {"paper": rec["id"], "question": key, "fact": str(f["fact"])[:300],
                    "study_type": st if st in STUDY_TYPES else "other",
                    "species": str(f.get("species") or "").lower() or None, "population": f.get("population"),
                    "n": int(n_sub) if n_sub and n_sub == int(n_sub) else None, "route": f.get("route"),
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
        queue = [i for i in queue if i not in held and self.source_text(self.state["records"][i])][: (len(ids) if ids else s["read_cap"])]
        if held:
            self.log("Reader", "translation rule: not read", held)
        self.progress("Reader", f"Reading {len(queue)} papers, one per request ({len(held)} non-English held back "
                                "until an expert translation arrives)")
        qlist = "\n".join(f"- {k}: {q['text']}" for k, q in self.questions.items())
        keys = list(self.questions)

        def one(rid):
            rec = self.state["records"][rid]
            return self.llm.json(self.reader_prompt(rec, qlist, keys), label=f"read {rec['year']}", agent="Reader",
                                 max_seconds=240)

        results = net.parallel(one, queue, deadline_s=60 + 240 * max(1, len(queue)) / s["model_workers"],
                               workers=s["model_workers"])
        total = 0
        for rid, got in zip(queue, results):
            if got is None:
                continue                                      # no answer: left unread, so a re-run retries it
            total += len(self.facts_from(self.state["records"][rid], got))
            self.state["read"].append(rid)
        self.progress("Reader", f"{total} facts recorded from {sum(r is not None for r in results)} papers")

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
        if fact.get("species") and fact["species"] != "human":
            fact["issues"].append(("code", f"{fact['species']} data, not human", "minor"))

    def set_status(self, fact):
        sev = [i[2] for i in fact["issues"]]
        fact["status"] = "rejected" if "reject" in sev else "challenged" if "major" in sev else "verified"
        fact["major_issues"] = [i[1] for i in fact["issues"] if i[2] in ("major", "reject")]

    def check(self):
        L = self.state["ledger"]
        for f in L.values():
            self.code_check(f)
        ok = {fid: f for fid, f in L.items() if not any(i[2] == "reject" for i in f["issues"])}
        labels = {f"F{k}": fid for k, fid in enumerate(ok, 1)}
        listing = "\n".join(f"{lab} | {ok[fid]['question']} | {self.state['records'][ok[fid]['paper']]['year']} | "
                            f"{ok[fid]['species']} | {ok[fid]['study_type']} | n={ok[fid]['n']} | {ok[fid]['fact']} | "
                            f"dose: {ok[fid].get('dose')} | mg/day: {ok[fid].get('dose_mg_per_day_max')}" for lab, fid in labels.items())
        got = self.llm.json(f"""You are the Sceptic reviewing an evidence ledger about {self.drug}. Look across ALL facts for problems
code can't see. Allowed issue codes only: {list(ISSUES)}. "not_about_drug" includes papers where the compound is only a
lab reagent, research tool or a different substance. Use duplicate_of / conflicts_with with the other fact's label.
FACTS:
{listing or "(none)"}
Return a JSON list (only facts with a problem): [{{"f": "F1", "code": "duplicate_of", "other": "F3 or null", "why": "max 20 words"}}]""",
                            label="sceptic review", agent="Sceptic") if labels else []
        n_issues = 0
        for a in got if isinstance(got, list) else []:
            if not isinstance(a, dict) or a.get("f") not in labels or a.get("code") not in ISSUES:
                continue
            f = L[labels[a["f"]]]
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
    def confidence(self, model_conf, facts):
        """v4.1 rules in code: 'high' needs a verified, first-hand, controlled human study read beyond the abstract
        with at least min_n_for_high participants; only small or unsized studies -> 'low'."""
        conf = model_conf if model_conf in ("high", "moderate", "low") else "low"
        human = [f for f in facts if f["status"] == "verified" and f.get("species") == "human" and not f.get("secondary")]
        if not human:
            return "low"
        n_min = self.settings["min_n_for_high"]
        strong = [f for f in human if f["study_type"] in CONTROLLED and f["read_from"] != "abstract only" and (f.get("n") or 0) >= n_min]
        if conf == "high" and not strong:
            conf = "moderate"
        if conf != "low" and all((f.get("n") or 0) < n_min for f in human):
            conf = "low"
        return conf

    def gaps(self, key):
        S = self.state
        tq = [t for t in S["translation_queue"] if t["status"].startswith("QUEUED") and (key in t["questions"] or not t["questions"])]
        req = [o for o in S["outbox"] if o["status"].startswith(("AWAITING", "APPROVED")) and key in S["triage"].get(o["record"], {}).get("relevant_to", [])]
        unread = [i for i, t in S["triage"].items() if key in t.get("relevant_to", []) and t.get("priority") == "high"
                  and i not in S["read"] and self.may_read(S["records"][i])]
        out = []
        if tq:
            out.append(f"{len(tq)} relevant non-English paper(s) awaiting expert translation (" +
                       ", ".join(f"{S['records'][t['record']]['year']} {t['language']}" for t in tq[:4]) + ")")
        if req:
            out.append(f"{len(req)} library request(s) not yet received")
        if unread:
            out.append(f"{len(unread)} high-priority paper(s) not read yet")
        return out

    def brief(self):
        L = self.state["ledger"]
        if self.state.get("briefing"):
            self.state["history"].append(self.state["briefing"])
        answers = {}

        def one(key):
            q = self.questions[key]
            facts = {fid: f for fid, f in L.items() if f["question"] == key and f["status"] in ("verified", "challenged")}
            labels = {f"F{k}": fid for k, fid in enumerate(facts, 1)}
            listing = "\n".join(f"{lab} [{facts[fid]['status']}{', second-hand' if facts[fid].get('secondary') else ''}] "
                                f"{self.state['records'][facts[fid]['paper']]['year']} {facts[fid]['study_type']}, "
                                f"{facts[fid]['species']}, n={facts[fid]['n']}: {facts[fid]['fact']}" for lab, fid in labels.items())
            got = self.llm.json(f"""Write the answer to this question about {self.drug} using ONLY the facts below.
QUESTION: {q['text']}
FACTS (challenged ones are disputed; say so if you use them):
{listing or "(no facts yet)"}
Return JSON: {{"answer": "2-3 sentences, plain language", "points": [{{"f": "F1", "sentence": "max 30 words"}}] (max 4),
"confidence": "high|moderate|low", "caveat": "one sentence"}}""", label=f"brief {key}", agent="Briefing") if facts else None
            got = got if isinstance(got, dict) else {}
            pts = [{"fact": labels[p["f"]], "text": str(p.get("sentence") or "")[:250]}
                   for p in got.get("points") or [] if isinstance(p, dict) and p.get("f") in labels][:4]
            answer = str(got.get("answer") or ("No checked evidence answers this yet." if not facts else
                                               "The model gave no answer; see the evidence table."))
            cited = " ".join(facts[p["fact"]]["fact"] + " " + (facts[p["fact"]].get("quote") or "") for p in pts)
            if pts and not numbers(answer) <= numbers(cited + " " + " ".join(f["fact"] for f in facts.values())):
                answer += " (Some numbers in this answer could not be matched to the cited facts: check the table.)"
            return key, {"question": q["text"], "answer": answer, "points": pts, "caveat": str(got.get("caveat") or ""),
                         "confidence": self.confidence(got.get("confidence"), list(facts.values())),
                         "fact_ids": list(facts), "gaps": self.gaps(key)}

        for res in net.parallel(one, list(self.questions), deadline_s=400, workers=self.settings["model_workers"]):
            if res:
                answers[res[0]] = res[1]
        self.state["briefing"] = {"time": now(), "model": self.llm.current, "answers": answers}
        self.progress("Briefing", f"Briefing written for {len(answers)} question(s)")

    # ---------- the Investigator ----------
    def gather_context(self, question, keywords, k_facts=10, k_papers=10):
        qw = set(words(question + " " + " ".join(keywords)))
        rank = lambda items, k: [(key, t) for s, key, t in sorted(((len(qw & set(words(t))), key, t) for key, t in items),
                                                                    reverse=True)[:k] if s > 0]
        S = self.state
        facts = rank([(fid, f"{f['fact']} {f.get('dose') or ''} {f.get('population') or ''} {S['records'][f['paper']]['year']} "
                            f"{S['records'][f['paper']]['title']}") for fid, f in S["ledger"].items()
                      if f["status"] in ("verified", "challenged")], k_facts)
        papers = rank([(rid, f"{r['year']} {r['title']} {r.get('authors', '')[:80]} {(r.get('abstract') or '')[:400]}")
                       for rid, r in S["records"].items() if self.may_read(r)], k_papers)
        labels = {f"F{i}": ("fact", fid, t) for i, (fid, t) in enumerate(facts, 1)}
        labels.update({f"R{i}": ("paper", rid, t) for i, (rid, t) in enumerate(papers, 1)})
        return labels

    def try_answer(self, question, labels):
        if not labels:
            return None
        listing = "\n".join(f"{lab}: {t[:450]}" + (f" [status: {self.state['ledger'][key]['status']}]" if kind == "fact" else "")
                            for lab, (kind, key, t) in labels.items())
        got = self.llm.json(f"""Answer the client's question using ONLY the items below (F = checked facts with quotes,
R = papers: year, title, authors, abstract). If they don't answer it, say so.
QUESTION: {question}
ITEMS:
{listing}
Return JSON: {{"answerable": true/false, "answer": "max 80 words", "cites": ["F1", "R3"], "missing": "what would be needed, one sentence"}}""",
                            label="investigator: answer", agent="Investigator")
        if not isinstance(got, dict):
            return None
        cites = [c for c in got.get("cites") or [] if c in labels]
        support = " ".join(labels[c][2] for c in cites)
        ans = str(got.get("answer") or "")
        checks = {"has_citations": bool(cites), "numbers_in_sources": numbers(ans) <= numbers(support) if cites else False}
        return {"answer": ans, "cites": cites, "missing": str(got.get("missing") or ""),
                "ok": bool(got.get("answerable")) and all(checks.values()), "checks": checks}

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
                         f"{sum(v[0] == 'paper' for v in labels.values())} papers -> " + ("answered" if result and result["ok"] else "not enough"))
            added = []
            if not (result and result["ok"]) and search:
                more, added = self.investigate(question, keywords or [w for w in words(question) if len(w) > 3][:5], max_new)
                steps += more
                labels = self.gather_context(question, keywords)
                result = self.try_answer(question, labels)
                steps.append("answered with the new evidence" if result and result["ok"] else "still not enough to answer")
            ok = bool(result and result["ok"])
            entry = {"time": now(), "question": question, "model": self.llm.current, "steps": steps, "added_papers": added,
                     "answer": result["answer"] if ok else None, "missing": (result or {}).get("missing", ""),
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
                "read": len(S["read"]), "facts": len(S["ledger"]),
                **{s: sum(f["status"] == s for f in S["ledger"].values()) for s in ("verified", "challenged", "rejected")},
                "library_requests": len(S["outbox"]), "approved": sum(o["status"].startswith("APPROVED") for o in S["outbox"]),
                "translation_queue": len(S["translation_queue"]), "model_calls": len(S["calls"]),
                "models_used": sorted({c["model"] for c in S["calls"] if c["ok"]}),
                "minutes": round(sum((S["meta"].get("stage_seconds") or {}).values()) / 60, 1),
                "fake_quote_overlap": (S["meta"].get("fake_quote_test") or {}).get("best_overlap")}
