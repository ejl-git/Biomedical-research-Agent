"""Evidence Agent: the client-facing Streamlit app. All the agents live in the evidence_agent package.

Flow: 0 model mode -> 1 compound (scope guard) -> 2 names to search -> 3 languages -> 4 your questions -> 5 run ->
results (briefing, evidence, library, ask). Nothing runs before the mode is chosen.
Secrets (Streamlit Cloud: App settings -> Secrets):
  GOOGLE_API_KEY = "..."      required (both modes)
  CONTACT_EMAIL = "..."       optional, sent to Unpaywall when looking for free full texts
  LIBRARY_RESOLVER_URL = "..." optional, your library's OpenURL link resolver (for "Find it at my library" links)
"""
import os
import json
import time
import datetime
import threading
import html as _h
import streamlit as st

st.set_page_config(page_title="Evidence Agent", page_icon="💊", layout="wide")
for k in ("GOOGLE_API_KEY", "CONTACT_EMAIL", "LIBRARY_RESOLVER_URL"):
    try:
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
    except Exception:
        pass

st.markdown("""<style>
.block-container {max-width: 1180px; padding-top: 1.6rem;}
#hero {background: linear-gradient(120deg, #0f3d56 0%, #14706f 100%); color: #fff; border-radius: 14px; padding: 24px 30px; margin-bottom: 10px;}
#hero h1 {margin: 0 0 6px; font-size: 29px; font-weight: 700; color: #fff; padding: 0;}
#hero p {margin: 0; opacity: .92; font-size: 15px; color: #fff;}
.chips {margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); padding: 3px 12px; border-radius: 999px; font-size: 12.5px; color: #fff;}
.card {border: 1px solid #d5e8e8; border-radius: 12px; padding: 16px 18px; background: #f7fbfb; min-height: 140px;}
.card h3 {margin: 0 0 6px; font-size: 19px;}
.card p {margin: 4px 0; color: #44535a; font-size: 14px;}
.steps {color: #5b6b73; font-size: 13px; margin-bottom: 6px;}
#MainMenu, footer {visibility: hidden;}
</style>""", unsafe_allow_html=True)

ss = st.session_state
STEPS = ["Model", "Compound", "Names", "Languages", "Questions", "Run"]


def hero(title, text, chips=()):
    st.markdown(f'<div id="hero"><h1>{_h.escape(title)}</h1><p>{_h.escape(text)}</p>'
                + ('<div class="chips">' + "".join(f'<span class="chip">{_h.escape(c)}</span>' for c in chips) + "</div>"
                   if chips else "") + "</div>", unsafe_allow_html=True)


def step_bar(i):
    st.markdown('<div class="steps">' + " › ".join(f"<b>{s}</b>" if j == i else s for j, s in enumerate(STEPS)) + "</div>",
                unsafe_allow_html=True)


def reset(*keys):
    for k in keys:
        ss.pop(k, None)


# =====================================================================================================================
# Step 0: model mode. Nothing else runs (the agent package isn't even imported) until one is chosen.
# =====================================================================================================================
MODES = {"dev": ("Development", "Gemini Flash-Lite", "Fast, with a high free daily limit. For building and testing."),
         "final": ("Final", "Gemma 4", "Open-weights model for the run you submit. Slower, with a lower free limit.")}
if "mode" not in ss:
    hero("Evidence Agent", "A team of AI agents that reviews the published evidence on a drug or compound: it searches "
         "every era and language, fetches and reads papers, and checks every quote and number against its source.")
    step_bar(0)
    st.subheader("Choose the model mode")
    cols = st.columns(2, gap="large")
    for col, (mode, (name, model, blurb)) in zip(cols, MODES.items()):
        with col:
            st.markdown(f'<div class="card"><h3>{name}: {model}</h3><p>{_h.escape(blurb)}</p></div>', unsafe_allow_html=True)
            if st.button(f"Run in {name} mode", key=f"mode_{mode}", type="primary" if mode == "dev" else "secondary",
                         width="stretch"):
                ss["mode"] = mode
                st.rerun()
    st.stop()

import pandas as pd
import evidence_agent as EA
import evidence_agent.text

assert set(MODES) == set(EA.MODEL_SETS)
MODE_NAME = f"{MODES[ss['mode']][0]} ({MODES[ss['mode']][1]})"
if not os.environ.get("GOOGLE_API_KEY"):
    st.error("No GOOGLE_API_KEY found. Add it under App settings → Secrets, then reboot the app.")
    st.stop()
if ss.get("llm_mode") != ss["mode"]:
    ss["llm"], ss["llm_mode"] = EA.LLM(ss["mode"]), ss["mode"]
    if "run" in ss:                                          # switching mode keeps the evidence, changes the model
        ss["run"].llm = EA.LLM(ss["mode"], call_log=ss["run"].state["calls"])
        ss["run"].mode = ss["run"].state["meta"]["mode"] = ss["mode"]
LLM = ss["llm"]
SETUP_KEYS = ("compound", "found", "scope", "planner", "qcheck_ver", "use_caps", "confirm_new", "name_rows", "names_ver", "names", "langs", "lang_ticks", "langs_ver",
              "languages", "qtext",
              "qcheck", "questions", "run", "worker", "last")

with st.sidebar:
    st.markdown(f"**Model mode:** {MODE_NAME}")
    st.caption(" → ".join(EA.MODEL_SETS[ss["mode"]]))
    if st.button("Change model mode", width="stretch"):
        reset("mode"); st.rerun()
    if "compound" in ss:
        st.markdown(f"**Compound:** {ss['compound']}")
        if st.button("Start a new search", width="stretch", key="new_search_sidebar"):
            if "run" in ss:
                ss["confirm_new"] = "sidebar"     # results exist: ask first, right here in the sidebar (always in view)
            else:
                reset(*SETUP_KEYS)
            st.rerun()


# =====================================================================================================================
# Step 1: compound and scope guard
# =====================================================================================================================
def step_compound():
    hero("Evidence Agent", "Which drug or compound do you want the evidence on? Old, obscure and investigational "
         "compounds are fine; anything that isn't a drug or compound is refused.", [f"Mode: {MODE_NAME}"])
    step_bar(1)
    with st.form("compound_form"):
        name = st.text_input("Drug or compound", placeholder="Type a generic, chemical or trade name")
        go = st.form_submit_button("Continue", type="primary")
    with st.expander("Or load a saved run (state.json)"):
        up = st.file_uploader("Saved run", type=["json"], label_visibility="collapsed")
        if up is not None:
            try:
                state = json.load(up)
                assert "meta" in state and "ledger" in state, "no evidence ledger in it"
                run = EA.Run.from_state(state, ss["mode"], llm=EA.LLM(ss["mode"]))
                ss.update(run=run, compound=run.drug)
                st.rerun()
            except Exception as e:
                st.error(f"That file can't be loaded: {e}")
    if go and name.strip():
        with st.spinner("Planner: looking the compound up in PubChem and ChEMBL…"):
            planner = EA.Planner(LLM, name.strip())
            scope = planner.check_compound()
        ss.update(compound=planner.compound, found=planner.found, scope=scope, planner=planner)
        st.rerun()


def step_refused():
    scope = ss["scope"]
    hero("Evidence Agent", "This service reviews the evidence on drugs and compounds.", [f"Mode: {MODE_NAME}"])
    step_bar(1)
    st.error(f"**Out of scope.** {scope['refusal']}\n\nThis service only reviews the published evidence on single, "
             "defined drugs and compounds.")
    if scope.get("rule"):
        st.caption("Rule applied: " + scope["rule"])
    c1, c2 = st.columns(2)
    if c1.button("Try another name", type="primary", width="stretch"):
        reset("compound", "found", "scope"); st.rerun()
    if c2.button("Override: search it anyway", width="stretch"):
        scope["overridden"] = datetime.datetime.now().isoformat(timespec="seconds")
        st.rerun()
    st.caption("An override is saved with the run, so the report shows that a person let it through.")


# =====================================================================================================================
# Step 2: names
# =====================================================================================================================
def name_rows(cls):
    return [i for i, n in enumerate(ss["name_rows"]) if n["cls"] == cls]


def names_editor(idx, key, height=None):
    """One tickable table for some of the names; returns {row index: ticked}."""
    if not idx:
        return {}
    df = pd.DataFrame([{"Search": ss["name_rows"][i]["tick"], "Name": ss["name_rows"][i]["name"],
                        "Source": ss["name_rows"][i]["source"]} for i in idx])
    ed = st.data_editor(df, hide_index=True, width="stretch", key=f"{key}_{ss['names_ver']}", height=height or "auto",
                        column_config={"Search": st.column_config.CheckboxColumn(width="small"),
                                       "Name": st.column_config.TextColumn(disabled=True),
                                       "Source": st.column_config.TextColumn(disabled=True)})
    return {i: bool(v) for i, v in zip(idx, ed["Search"])}


def step_names():
    found = ss["found"]
    hero(f"Evidence Agent: {ss['compound']}", "Choose the names to search with.", [f"Mode: {MODE_NAME}"])
    step_bar(2)
    st.success(f"**{ss['compound']}**: {ss['scope']['why']}." + (" (Scope guard overridden.)" if ss["scope"].get("overridden") else ""))
    if ss["scope"].get("resolved_to"):
        st.warning(f"The registries matched this name to **{ss['scope']['resolved_to']}**. Check that this is the compound "
                   "you meant before choosing names.")
    if ss["scope"].get("rule"):
        st.caption("Rule applied: " + ss["scope"]["rule"])
    if "name_rows" not in ss:
        with st.spinner(f"Planner: sorting {len(found['names'])} registry names (one model request)…"):
            ss["name_rows"] = [dict(n) for n in ss["planner"].names()]
        ss["names_ver"] = time.time_ns()           # a fresh widget key per compound, so old ticks never carry over
    rows = ss["name_rows"]
    st.subheader("Which names should the agents search for?")
    n_junk = len(name_rows("junk"))
    st.caption(f"{len(rows)} names from PubChem and ChEMBL, after code removed registry codes, catalogue numbers and "
               f"duplicate spellings, and the model sorted the rest. Only the core names (official generic names "
               f"first, then the main trade names, at most 15) are pre-ticked; searches use at most "
               f"{EA.MAX_SEARCH_NAMES} names. {n_junk} entries that aren't usable names are set aside below; you can restore any of them.")
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Tick all", key="names_all"):
        for n in rows:
            n["tick"] = n["cls"] != "junk" or n["tick"]
        ss["names_ver"] += 1; st.rerun()
    if c2.button("Untick all", key="names_none"):
        for n in rows:
            n["tick"] = n["cls"] == "typed"
        ss["names_ver"] += 1; st.rerun()
    ticks = {i: True for i in name_rows("typed")}
    for cls in ("added", "generic", "trade", "foreign", "abbreviation", "code"):
        idx = name_rows(cls)
        if idx:
            st.markdown(f"**{EA.CLASSES.get(cls, 'Names you added')}** ({len(idx)})")
            if cls == "abbreviation":
                st.caption("Short forms often mean other things too (for example a lab reagent), so ticking them can "
                           "bring in many unrelated papers and slow the searches. Leave them unticked unless you need them.")
            ticks.update(names_editor(idx, f"ed_{cls}"))
    chem = name_rows("chemical")
    if chem:
        rep = [i for i in chem if rows[i].get("representative")]
        rest = [i for i in chem if i not in rep]
        st.markdown(f"**{EA.CLASSES['chemical']}** ({len(chem)}: one shown, the variants below)")
        ticks.update(names_editor(rep, "ed_chem_rep"))
        if rest:
            with st.expander(f"{len(rest)} more chemical-name variants"):
                ticks.update(names_editor(rest, "ed_chem_rest", height=min(420, 38 + 35 * len(rest))))
    for cls, label in (("related", f"{EA.CLASSES['related']}: unticked by default"),
                       ("junk", f"Show excluded ({n_junk}): catalogue labels, run-together names, other substances")):
        idx = name_rows(cls)
        if idx:
            with st.expander(f"{label} ({len(idx)})" if cls == "related" else label):
                ticks.update(names_editor(idx, f"ed_{cls}", height=min(420, 38 + 35 * len(idx))))
    with st.form("add_name_form", clear_on_submit=True):
        c1, c2 = st.columns([4, 1])
        new = c1.text_input("Add a name you know", label_visibility="collapsed", placeholder="Add a name you know")
        if c2.form_submit_button("Add", width="stretch") and new.strip():
            for i, v in ticks.items():
                rows[i]["tick"] = v
            if new.strip().lower() not in {n["name"].lower() for n in rows}:
                rows.append({"name": new.strip(), "source": "you", "tick": True, "cls": "added", "cls_by": "you"})
            ss["names_ver"] += 1; st.rerun()
    chosen = [rows[i]["name"] for i in sorted(ticks) if ticks[i]]
    if ss["compound"].lower() not in [c.lower() for c in chosen]:
        chosen = [ss["compound"]] + chosen
    too_many = len(chosen) > EA.MAX_SEARCH_NAMES
    st.caption(f"{len(chosen)} names chosen ({ss['compound']} itself is always searched).")
    if too_many:
        st.error(f"**Too many names: {len(chosen)} ticked, and the searches can use at most {EA.MAX_SEARCH_NAMES}.** "
                 "Very long name lists make Europe PMC searches time out. Untick some (other-language spellings and "
                 "rare trade names add little), or use Untick all and tick the ones you need.")
    c1, c2 = st.columns([3, 1])
    if c1.button("Continue", type="primary", width="stretch", disabled=too_many):
        for i, v in ticks.items():
            rows[i]["tick"] = v
        ss["names"] = chosen
        st.rerun()
    if c2.button("Back", width="stretch"):
        reset("compound", "found", "scope", "name_rows", "names_ver"); st.rerun()


# =====================================================================================================================
# Step 3: languages (nothing ticked: the client chooses)
# =====================================================================================================================
def step_languages():
    hero(f"Evidence Agent: {ss['compound']}", "Choose the languages to cover.", [f"Mode: {MODE_NAME}", f"{len(ss['names'])} names"])
    step_bar(3)
    if "langs" not in ss:
        with st.spinner("Planner: finding which languages this compound's literature is written in (Europe PMC)…"):
            ss["langs"] = EA.Planner.languages(ss["names"])
        ss["lang_ticks"], ss["langs_ver"] = {l["code"]: False for l in ss["langs"]}, time.time_ns()
    st.subheader("Which languages should the agents cover?")
    st.caption("Found in Europe PMC for the names you chose, in alphabetical order. None are ticked: choose the ones you "
               "want. Non-English papers are searched and skimmed (title and abstract), but only count as evidence once an expert translation "
               "arrives (the translation rule).")
    if not ss["langs"]:
        st.error("**Couldn't detect the languages.** Europe PMC didn't answer in time (it is sometimes slow). "
                 "Retry, or go on with English only and add languages later by starting again.")
        c1, c2, c3 = st.columns([1, 1, 2])
        if c1.button("Retry", type="primary", width="stretch", key="langs_retry"):
            reset("langs", "lang_ticks", "langs_ver"); st.rerun()
        if c2.button("English only", width="stretch", key="langs_eng"):
            ss["langs"] = [{"code": "eng", "name": "English", "records": 0, "sample_only": True, "unknown": True}]
            ss["lang_ticks"] = {"eng": True}; ss["langs_ver"] += 1; st.rerun()
        if c3.button("Back", width="stretch", key="langs_back_fail"):
            reset("names", "langs", "lang_ticks", "langs_ver"); st.rerun()
        return
    if any(l.get("sample_only") for l in ss["langs"]):
        st.caption("A count marked 'in sample' couldn't be fetched exactly: it is the number of that language's "
                   "papers seen in a sample of the literature." if not ss["langs"][0].get("unknown") else
                   "Languages weren't detected, so only English is offered.")
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Tick all", key="langs_all"):
        ss["lang_ticks"] = {c: True for c in ss["lang_ticks"]}; ss["langs_ver"] += 1; st.rerun()
    if c2.button("Untick all", key="langs_none"):
        ss["lang_ticks"] = {c: False for c in ss["lang_ticks"]}; ss["langs_ver"] += 1; st.rerun()
    edited = st.data_editor(pd.DataFrame([{"Cover": ss["lang_ticks"].get(l["code"], False), "Language": l["name"],
                                           "Papers in Europe PMC": ("not counted" if l.get("unknown") else
                                                                    f"{l['records']:,}" + (" (in sample)" if l.get("sample_only") else "")),
                                           "Code": l["code"]} for l in ss["langs"]]),
                            hide_index=True, width="stretch", key=f"ed_langs_{ss['langs_ver']}",
                            column_config={"Cover": st.column_config.CheckboxColumn(),
                                           "Language": st.column_config.TextColumn(disabled=True),
                                           "Papers in Europe PMC": st.column_config.TextColumn(disabled=True),
                                           "Code": st.column_config.TextColumn(disabled=True)})
    chosen = [r["Code"] for _, r in edited.iterrows() if r["Cover"]]
    if not chosen:
        st.info("Tick at least one language to continue.")
    c1, c2 = st.columns([3, 1])
    if c1.button("Continue", type="primary", width="stretch", disabled=not chosen):
        ss["lang_ticks"] = {r["Code"]: bool(r["Cover"]) for _, r in edited.iterrows()}
        ss["languages"] = chosen
        st.rerun()
    if c2.button("Back", width="stretch"):
        reset("names", "langs", "lang_ticks", "langs_ver"); st.rerun()


# =====================================================================================================================
# Step 4: questions (no defaults: the client writes their own)
# =====================================================================================================================
def step_questions():
    hero(f"Evidence Agent: {ss['compound']}", "What do you need to know?",
         [f"Mode: {MODE_NAME}", f"{len(ss['names'])} names", f"{len(ss['languages'])} languages"])
    step_bar(4)
    st.subheader("Your questions")
    st.caption("One question per line. The evidence is organised around them: each gets a cited answer, a confidence "
               "level and what's still missing.")
    text = st.text_area("Questions", value=ss.get("qtext", ""), height=140, label_visibility="collapsed",
                        placeholder="One question per line")
    c1, c2 = st.columns([3, 1])
    if c1.button("Check my questions", type="primary", width="stretch"):
        qs = [q.strip() for q in text.splitlines() if q.strip()]
        if not qs:
            st.warning("Write at least one question.")
        else:
            with st.spinner("Planner: checking the questions and working out how to read each one…"):
                qc = ss["planner"].questions(ss["names"], qs)        # one small request per question, in parallel
                ss["qcheck"], ss["qtext"], ss["qcheck_ver"] = qc, text, time.time_ns()
            st.rerun()
    if c2.button("Back", width="stretch"):
        reset("languages", "qcheck"); st.rerun()
    if "qcheck" in ss:
        for q in [q for q in ss["qcheck"] if not q["on_topic"]]:
            st.error(f"**Out of scope:** “{q['text']}”. {q['why'] or 'It does not look like a question about the compound.'}")
            q["override"] = st.checkbox("Keep it anyway (override)", key=f"ovr_{q['key']}")
        keep = [q for q in ss["qcheck"] if q["on_topic"] or q.get("override")]
        if keep:
            st.markdown("#### How the agents will read your questions")
            st.caption("Check these before the run. The agents search, skim, read, check and grade confidence within the "
                       "scope you confirm here, and the briefing restates it. Change anything that isn't what you meant.")
        edits = {}
        for q in keep:
            sc, v = q["scope"], ss["qcheck_ver"]
            with st.container(border=True):
                st.markdown(f"**{q['text']}**")
                st.caption(f"Read as: {sc['interpretation']}")
                notes = [f"Assumption: {x}" for x in sc.get("assumptions") or []] + \
                        [f"To clarify: {x}" for x in sc.get("ambiguities") or []]
                if notes:
                    st.markdown("\n".join(f"- {_h.escape(n)}" for n in notes))
                c1, c2 = st.columns(2)
                sp = c1.multiselect("Include studies of", list(EA.SPECIES), default=sc.get("species") or list(EA.SPECIES),
                                    format_func=EA.SPECIES.get, key=f"pop_{q['key']}_{v}",
                                    help="All three unless your question limits it. Studies outside what you tick are "
                                         "set aside and counted in the run report, never used for the answer.")
                sts = c2.multiselect("Study types (none ticked = all)", EA.text.STUDY_TYPES, default=sc.get("study_types") or [],
                                     key=f"st_{q['key']}_{v}")
                c1, c2, c3 = st.columns([1, 1, 1])
                limit = c1.checkbox("Limit the years", value=bool(sc.get("from_year")), key=f"yl_{q['key']}_{v}",
                                    help=("Read from your question: " + sc["years_from"]) if sc.get("years_from") else None)
                this_year = datetime.date.today().year
                y0 = c2.number_input("From", 1800, this_year, int(sc.get("from_year") or 1950), key=f"y0_{q['key']}_{v}", disabled=not limit)
                y1 = c3.number_input("To", 1800, this_year, int(min(sc.get("to_year") or this_year, this_year)),
                                     key=f"y1_{q['key']}_{v}", disabled=not limit)
                outcome = st.text_input("What counts as the answer (e.g. units)", value=sc.get("outcome") or "",
                                        key=f"oc_{q['key']}_{v}")
                if not sp:
                    st.warning("Tick at least one kind of study (people, animals or lab studies).")
                edits[q["key"]] = dict(species=sorted(sp) or sorted(EA.SPECIES), study_types=sts, outcome=outcome,
                                       from_year=int(y0) if limit else None, to_year=int(y1) if limit else None)
        if keep:
            st.success(f"{len(keep)} question(s) ready.")
            if st.button("Confirm and continue", type="primary"):
                for q in keep:
                    e = edits[q["key"]]
                    EA.Planner.confirm(q, **{k: e[k] for k in ("species", "study_types", "outcome", "from_year", "to_year")})
                ss["questions"] = keep
                st.rerun()


# =====================================================================================================================
# Step 5: run, with live progress
# =====================================================================================================================
def step_run_setup():
    hero(f"Evidence Agent: {ss['compound']}", "Ready to run the agents.",
         [f"Mode: {MODE_NAME}", f"{len(ss['names'])} names", f"{len(ss['languages'])} languages", f"{len(ss['questions'])} questions"])
    step_bar(5)
    st.markdown(f"**Compound check:** {_h.escape(ss['scope'].get('why') or '')}" +
                (" *(refused, overridden by you)*" if ss["scope"].get("overridden") else "") +
                f"  \n<small>Rule applied: {_h.escape(ss['scope'].get('rule') or '')}</small>  \n" +
                "**Names:** " + ", ".join(ss["names"]) + "  \n**Languages:** " +
                ", ".join(EA.lang_name(c) for c in ss["languages"]) + "  \n**Questions:**\n" +
                "\n".join(f"- {q['text']}" + (" *(scope guard overridden)*" if q.get("override") else "") +
                          f"  \n  <small>Scope: {_h.escape(EA.scope_text(q))}</small>" for q in ss["questions"]), unsafe_allow_html=True)
    st.info("**Full coverage.** The Triage agent skims every paper found (it reads each title and abstract and decides "
            "which papers are worth reading in full, 10 per request), and the Reader reads every "
            "paper it marks relevant (one per request), so nothing is left out for cost reasons.")
    read_cap = triage_cap = None
    with st.expander("Advanced: limit time and cost"):
        st.caption("Only needed to keep a run short on purpose, for example on a low daily model limit. A limited run "
                   "says so in its report, and the briefing lists relevant papers it didn't read.")
        if st.checkbox("Limit the number of papers", key="use_caps"):
            c1, c2 = st.columns(2)
            triage_cap = int(c1.number_input("Most papers to skim (title and abstract)", 10, 2000, 200, step=10,
                                             help="The Triage agent reads each title and abstract and decides which "
                                                  "papers are worth reading in full."))
            read_cap = int(c2.number_input("Most papers to read", 1, 500, 30, step=5))
    with st.expander("Advanced: confidence thresholds"):
        st.caption("Adjustable defaults. A study this size or larger meets the sample-size criterion; a size the paper "
                   "doesn't report counts as unknown, never as a failure.")
        c1, c2 = st.columns(2)
        n_h = int(c1.number_input("Smallest adequate study: people", 1, 10000, 20, key="n_human"))
        n_a = int(c2.number_input("Smallest adequate study: animals", 1, 10000, 10, key="n_animal"))
    est = EA.estimate(ss["langs"], ss["languages"], len(ss["questions"]), ss["mode"], triage_cap, read_cap)
    st.caption(f"Rough estimate for {MODE_NAME} mode: about {est['papers']} papers found, {est['triaged']} skimmed, "
               f"{est['read']} read; about {est['calls']} model requests and {est['minutes']} minutes. The real numbers "
               "depend on what the Scout finds.")
    c1, c2 = st.columns([3, 1])
    if c1.button("Run the agents", type="primary", width="stretch"):
        setup_calls = list(LLM.calls)
        run = EA.Run(ss["compound"], ss["names"], ss["languages"], ss["questions"], ss["mode"], ss["scope"],
                     settings={"read_cap": read_cap, "triage_cap": triage_cap,
                               "min_n": {"human": n_h, "animal": n_a, "in vitro": None},
                               "contact_email": os.environ.get("CONTACT_EMAIL", "")}, llm=EA.LLM(ss["mode"]))
        run.state["calls"][:0] = setup_calls
        run.meta["setup"] = {"names_offered": len(ss["name_rows"]), "languages_found": ss["langs"], "estimate": est,
                             "names_sorted": [{k: n.get(k) for k in ("name", "cls", "cls_by", "tick")} for n in ss["name_rows"]],
                             "caps": {"triage": triage_cap, "read": read_cap}}
        ss["run"] = run
        ss["worker"] = threading.Thread(target=run.run_all, daemon=True)
        ss["worker"].start()
        st.rerun()
    if c2.button("Back", width="stretch"):
        reset("questions"); st.rerun()


def show_progress(run):
    hero(f"Evidence Agent: {run.drug}", "The agents are working. This page updates as they go.", [f"Mode: {MODE_NAME}"])
    done = [s for s in EA.STAGES if s in run.meta["done"] or s in run.meta["errors"]]
    st.progress(len(done) / len(EA.STAGES), text=f"{len(done)} of {len(EA.STAGES)} stages done")
    with st.status("Working…", expanded=True):
        for t, agent, msg in run.status[-40:]:
            st.write(f"`{t[11:19]}` **{agent}**: {msg}")
    time.sleep(1.5)
    st.rerun()


# =====================================================================================================================
# Library: how to get each paper with no free copy (the client chooses a route and sends; the app sends nothing)
# =====================================================================================================================
SUMMARY_LABELS = {"triaged": "papers skimmed (title and abstract, by the Triage agent)",
                  "worth_reading": "worth reading in full", "read": "papers read", "outside_scope": "set aside by your scope",
                  "off_target": "off-target (reagent or other substance)"}


def library_tab(run):
    S = run.state
    run.settings["resolver_url"] = ss.get("resolver_url") or os.environ.get("LIBRARY_RESOLVER_URL", "")
    st.markdown("**Papers with no free copy.** For each one, choose how to get it: the links and texts below are the "
                "real routes (publisher, your library, interlibrary loan / document delivery, or the author). "
                "**The app never sends or buys anything.** When you have asked for a paper, mark it as requested; "
                "when the PDF arrives, upload it at the bottom of this tab and the agents read and check it.")
    with st.expander("Your library's link resolver (optional)"):
        st.caption("Most university and company libraries have an OpenURL link resolver (e.g. SFX, Alma, 360 Link). "
                   "Paste its base URL to get a 'Find it at my library' link for each paper. Ask your library, or "
                   "set LIBRARY_RESOLVER_URL in the app's secrets.")
        url = st.text_input("Resolver base URL", value=run.settings["resolver_url"], placeholder="https://…/openurl")
        if url != run.settings["resolver_url"]:
            ss["resolver_url"] = run.settings["resolver_url"] = url.strip()
    todo = [o for o in S["outbox"] if o["status"].startswith(("NEEDED", "REQUESTED"))]
    if todo:
        c1, c2 = st.columns(2)
        c1.download_button("Download all as a CSV (bulk document-delivery order)", run.ill_csv(),
                           file_name=f"{EA.run_name(run.drug)}_document_requests.csv", mime="text/csv", width="stretch")
        c2.download_button("Download all as text (to paste into a request form)", run.ill_text(),
                           file_name=f"{EA.run_name(run.drug)}_document_requests.txt", mime="text/plain", width="stretch")
    for o in S["outbox"]:
        rid, rec = o["record"], S["records"][o["record"]]
        head = f"{rec.get('year', '')} · {rec.get('title', '')[:110]}  ({o['status']})"
        with st.expander(head, expanded=False):
            st.caption(o["citation"])
            st.caption(f"Why it's needed: {o.get('reason') or '-'}")
            r = run.routes(rid)
            st.markdown("**How to get it**")
            links = []
            if r["publisher"]:
                links.append(f"1. **Publisher:** [{r['publisher']}]({r['publisher']}) shows whether you already have "
                             "access, or the price to buy this article (pay per view).")
            else:
                links.append("1. **Publisher:** no DOI in the record" + (f"; see [PubMed]({r['pubmed']})" if r["pubmed"] else "") + ".")
            links.append(f"2. **Your library:** [Find it at my library]({r['library']})" if r["library"]
                         else "2. **Your library:** set your library's link resolver above to get a direct link.")
            links.append("3. **Interlibrary loan / document delivery** (e.g. your library, the British Library, Subito): "
                         "the fields their forms ask for are below, or use the CSV above for several papers.")
            if r["author"]:
                links.append(f"4. **Author:** [draft an e-mail to {r['author']['name'] or r['author']['to']}]({r['author']['mailto']}) "
                             "(opens your own e-mail program; you review and send it).")
            else:
                links.append("4. **Author:** no author e-mail address in the record.")
            st.markdown("\n".join(links))
            st.code(r["ill"], language=None)
            if o["status"].startswith("NEEDED"):
                c1, c2, c3 = st.columns([2, 1, 1])
                route = c1.selectbox("How did you request it?", list(EA.ROUTES), format_func=EA.ROUTES.get, key=f"rt_{rid}")
                if c2.button("Mark as requested", key=f"rq_{rid}", width="stretch"):
                    run.mark_requested(rid, route); st.rerun()
                if c3.button("Not needed", key=f"nn_{rid}", width="stretch"):
                    run.mark_not_needed(rid); st.rerun()
    if not S["outbox"]:
        st.caption("Every paper worth reading had a free legal copy.")
    st.markdown("**Expert-translation queue** (machine gists are only for deciding what to read, never evidence)")
    st.dataframe(pd.DataFrame([{"Language": q["language"], "Citation": q["citation"][:160],
                                "Gist (machine)": q.get("gist (machine, triage only)") or "", "Status": q["status"]}
                               for q in S["translation_queue"]], columns=["Language", "Citation", "Gist (machine)", "Status"]),
                 width="stretch", hide_index=True)
    st.markdown("**A copy arrived?** Upload it and the paper is read and checked.")
    waiting = {o["record"]: o["citation"] for o in S["outbox"] if o["status"].startswith(("NEEDED", "REQUESTED"))}
    waiting.update({q["record"]: q["citation"] for q in S["translation_queue"] if q["status"].startswith("QUEUED")})
    if waiting:
        rid = st.selectbox("Paper", list(waiting), format_func=lambda r: waiting[r][:120])
        pdf = st.file_uploader("PDF", type=["pdf"], key="inbox_pdf")
        expert = st.checkbox("This is an expert English translation")
        if pdf is not None and st.button("Add and read it"):
            try:
                with st.spinner("Reading and checking…"):
                    run.add_document(rid, pdf.getvalue(), expert_translation=expert)
                st.success("Added. The briefing has been updated.")
            except Exception as e:
                st.error(str(e))
    else:
        st.caption("Nothing is waiting for a copy.")


# =====================================================================================================================
# Start a new search: back to the first screen, with a warning and a last chance to save the results
# =====================================================================================================================
def new_search_panel(run, where):
    """where: 'sidebar' (asked from the sidebar, so the question appears there, always in view) or 'end' (the
    bottom of the results)."""
    if where == "end" and ss.get("confirm_new") != "end":
        st.divider()
        st.markdown("**Finished with this compound?**")
        if st.button("Start a new search", type="primary", key="new_search_end"):
            ss["confirm_new"] = "end"; st.rerun()
        return
    if ss.get("confirm_new") != where:
        return
    with st.container(border=True):
        st.warning("**Start a new search?** The results for this compound will be cleared from the app. The free host "
                   "doesn't keep them, so download the run first if you want it (you can load it again later from the "
                   "first screen).")
        st.download_button("Download this run first (state.json)", data=json.dumps(run.state, indent=1, default=str),
                           file_name=f"{EA.run_name(run.drug)}_{run.mode}_state.json", mime="application/json",
                           key=f"save_before_new_{where}")
        c1, c2, c3 = (st.container(), st.container(), st.container()) if where == "sidebar" else st.columns(3)
        if c1.button(f"New search, keep {MODE_NAME.split(' (')[0]} mode", type="primary", key=f"new_keep_{where}", width="stretch"):
            reset(*SETUP_KEYS); st.rerun()
        if c2.button("Back to the very start (choose the mode again)", key=f"new_mode_{where}", width="stretch"):
            reset(*SETUP_KEYS, "mode"); st.rerun()
        if c3.button("Cancel", key=f"new_cancel_{where}", width="stretch"):
            reset("confirm_new"); st.rerun()


# =====================================================================================================================
# Results
# =====================================================================================================================
def results(run):
    S, summ = run.state, run.summary()
    hero(f"Evidence Agent: {run.drug}", "Cited answers from checked evidence. Every quote and number was verified against its source.",
         [f"Mode: {MODE_NAME}", f"{summ['papers']} papers", f"{summ['non_english']} non-English",
          f"{summ['verified']} verified facts", f"{summ['read']} papers read"])
    if run.meta["errors"]:
        st.warning("Some stages had problems: " + "; ".join(f"{k}: {v}" for k, v in run.meta["errors"].items()))
    tabs = st.tabs(["Briefing", "Evidence", "Library", "Ask", "Run report", "Save"])
    with tabs[0]:
        failed = [a for a in ((S.get("briefing") or {}).get("answers") or {}).values() if a.get("failed")]
        if failed:
            st.warning(f"The briefing for {len(failed)} question(s) couldn't be written: the model service was busy. "
                       "Retry it below: it reuses the checked evidence, so nothing is searched or read again.")
        if st.button("Retry briefing" if failed else "Rewrite the briefing", type="primary" if failed else "secondary",
                     key="retry_brief", help="Writes the briefing again from the checked evidence (a few model requests)."):
            with st.spinner("Writing the briefing from the checked evidence…"):
                run.retry_brief()
            st.rerun()
        st.markdown(EA.briefing_html(S), unsafe_allow_html=True)
    with tabs[1]:
        st.caption("Every fact the Reader recorded, with its status after the Sceptic's checks.")
        rows = [{"Status": f["status"], "Question": run.questions.get(f["question"], {}).get("text", f["question"])[:60],
                 "Fact": f["fact"], "Dose as written": f.get("dose") or "", "Second-hand": "yes" if f.get("secondary") else "",
                 "Issues": "; ".join(i[1] for i in f["issues"]), "Year": S["records"][f["paper"]]["year"],
                 "Paper": S["records"][f["paper"]]["title"][:90], "Read from": f["read_from"]} for f in S["ledger"].values()]
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("No facts yet.")
    with tabs[2]:
        library_tab(run)
    with tabs[3]:
        left, right = st.columns([2, 3], gap="large")
        with left:
            with st.form("ask_form"):
                q = st.text_area("Ask anything about " + run.drug, height=100)
                c1, c2 = st.columns(2)
                search = c1.checkbox("Search for new papers if needed", value=True)
                max_new = c2.slider("Max new papers to read", 1, 5, 3)
                go = st.form_submit_button("Ask", type="primary")
        with right:
            if go and q.strip():
                with st.spinner("The Investigator is working…"):
                    ss["last"] = run.ask(q.strip(), max_new=max_new, search=search)
            last = ss.get("last")
            if last:
                st.markdown(EA.answer_html(S, last), unsafe_allow_html=True)
                if last.get("refused") and st.button("Ask anyway (override the scope guard)"):
                    with st.spinner("The Investigator is working…"):
                        ss["last"] = run.ask(last["question"], force=True)
                    st.rerun()
            for a in reversed([a for a in S["asks"] if a is not last]):
                with st.expander(a["question"][:100]):
                    st.markdown(EA.answer_html(S, a), unsafe_allow_html=True)
    with tabs[4]:
        st.markdown("#### How the run went")
        st.dataframe(pd.DataFrame([{"Measure": SUMMARY_LABELS.get(k, k.replace("_", " ")), "Value": ", ".join(v) if isinstance(v, list) else str(v)}
                                   for k, v in summ.items()]), width="stretch", hide_index=True)
        st.markdown("**Eras** " + ("(decades from the compound's own publication record): " if run.meta.get("decade_counts")
                                   else "(Europe PMC counts were unavailable, so plain decades were used): ")
                    + ", ".join(e[2] for e in run.meta.get("eras", [])))
        cov = (S["coverage"] or [{}])[-1].get("table")
        if cov:
            st.markdown("**Coverage of the pool** (papers per era and language)")
            st.dataframe(pd.DataFrame(cov).T.rename(columns=EA.lang_name), width="stretch")
        ot = run.meta.get("off_target") or {}
        st.markdown(f"**Off-target uses detected:** {', '.join(ot.get('uses') or []) or 'none'}"
                    + (f" (words that lower a paper's skimming score: {', '.join(ot['words'])})" if ot.get("words") else ""))
        outs = [(i, t) for i, t in S["triage"].items() if t.get("outside_scope")]
        if outs:
            st.markdown(f"**Set aside by your confirmed scope:** {len(outs)} paper(s) studied a population outside it "
                        "(not off-target; shown here so you can check the scope was right)")
            st.dataframe(pd.DataFrame([{"Year": S["records"][i].get("year"), "Title": S["records"][i].get("title", "")[:120],
                                        "Why": "; ".join(t["outside_scope"].values())} for i, t in outs]),
                         width="stretch", hide_index=True)
        if S["library"]:
            st.markdown("**Full texts** (free legal copies; the note says why none was found)")
            st.dataframe(pd.DataFrame([{"Year": S["records"][i].get("year"), "Title": S["records"][i].get("title", "")[:100],
                                        "Read from": e.get("text_from"), "Route": e.get("route") or "", "Note": e.get("note") or ""}
                                       for i, e in S["library"].items()]), width="stretch", hide_index=True)
        unread = run.unread()
        if unread:
            st.markdown(f"**Not read:** {len(unread)} paper(s) marked worth reading were not read, and why")
            st.dataframe(pd.DataFrame([{"Year": u["year"], "Title": (u["title"] or "")[:110], "Why": u["why"]}
                                       for u in unread]), width="stretch", hide_index=True)
        netf = {k: v for k, v in (run.meta.get("network") or {}).items() if v}
        if netf:
            st.warning("Some requests failed after retries: " + "; ".join(f"{stage}: {v}" for stage, v in netf.items())
                       + ". Running the stages again (Save tab) retries them.")
        ft = run.meta.get("fake_quote_test")
        if ft:
            st.markdown(f"**Self-test:** a planted fake quote scored {ft['best_overlap']:.0%} word overlap and was "
                        + ("rejected." if ft["rejected"] else "NOT rejected."))
        if S["trace"]:
            st.markdown("**Agent log**")
            st.dataframe(pd.DataFrame(S["trace"])[["time", "agent", "action", "detail"]].astype(str).tail(300),
                         width="stretch", hide_index=True)
        if S["calls"]:
            st.markdown("**Model calls**")
            st.dataframe(pd.DataFrame(S["calls"]).astype(str), width="stretch", hide_index=True)
    with tabs[5]:
        st.caption("The free host forgets runs when it restarts. Download the run to keep it; load it from the first page.")
        st.download_button("Download this run (state.json)", data=json.dumps(S, indent=1, default=str),
                           file_name=f"{EA.run_name(run.drug)}_{run.mode}_state.json", mime="application/json")
        if st.button("Run the stages again (keeps what's already found)"):
            ss["worker"] = threading.Thread(target=run.run_all, daemon=True)
            ss["worker"].start()
            st.rerun()


# =====================================================================================================================
if "run" in ss:
    worker = ss.get("worker")
    if worker is not None and worker.is_alive():
        show_progress(ss["run"])
    else:
        results(ss["run"])
        new_search_panel(ss["run"], "end")
    with st.sidebar:
        new_search_panel(ss["run"], "sidebar")
elif "scope" not in ss:
    step_compound()
elif ss["scope"]["refusal"] and not ss["scope"].get("overridden"):
    step_refused()
elif "names" not in ss:
    step_names()
elif "languages" not in ss:
    step_languages()
elif "questions" not in ss:
    step_questions()
else:
    step_run_setup()
