"""Evidence Agent: the client-facing Streamlit app. All the agents live in the evidence_agent package.

Flow: 0 model mode -> 1 compound (scope guard) -> 2 names to search -> 3 languages -> 4 your questions -> 5 run ->
results (briefing, evidence, library, ask). Nothing runs before the mode is chosen.
Secrets (Streamlit Cloud: App settings -> Secrets):
  GOOGLE_API_KEY = "..."      required (both modes)
  CONTACT_EMAIL = "..."       optional, sent to Unpaywall when looking for free full texts
"""
import os
import json
import time
import datetime
import threading
import html as _h
import streamlit as st

st.set_page_config(page_title="Evidence Agent", page_icon="💊", layout="wide")
for k in ("GOOGLE_API_KEY", "CONTACT_EMAIL"):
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
SETUP_KEYS = ("compound", "found", "scope", "names_df", "ed_names", "names", "langs", "ed_langs", "languages", "qtext",
              "qcheck", "questions", "run", "worker", "last")

with st.sidebar:
    st.markdown(f"**Model mode:** {MODE_NAME}")
    st.caption(" → ".join(EA.MODEL_SETS[ss["mode"]]))
    if st.button("Change model mode", width="stretch"):
        reset("mode"); st.rerun()
    if "compound" in ss:
        st.markdown(f"**Compound:** {ss['compound']}")
        if st.button("Start a new compound", width="stretch"):
            reset(*SETUP_KEYS); st.rerun()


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
        with st.spinner("Looking the compound up in PubChem and ChEMBL…"):
            found = EA.gather_names(name.strip())
            scope = EA.check_compound(LLM, name.strip(), found["pubchem_found"], found["chembl"])
        ss.update(compound=name.strip(), found=found, scope=scope)
        st.rerun()


def step_refused():
    scope = ss["scope"]
    hero("Evidence Agent", "This service reviews the evidence on drugs and compounds.", [f"Mode: {MODE_NAME}"])
    step_bar(1)
    st.error(f"**Out of scope.** {scope['refusal']}\n\nThis service only reviews the published evidence on drugs and "
             "pharmaceutical compounds.")
    c1, c2 = st.columns(2)
    if c1.button("Try another name", type="primary", width="stretch"):
        reset("compound", "found", "scope"); st.rerun()
    if c2.button("Override: I'm sure this is a drug or compound", width="stretch"):
        scope["overridden"] = datetime.datetime.now().isoformat(timespec="seconds")
        st.rerun()
    st.caption("An override is saved with the run, so the report shows that a person let it through.")


# =====================================================================================================================
# Step 2: names
# =====================================================================================================================
def step_names():
    found = ss["found"]
    hero(f"Evidence Agent: {ss['compound']}", "Choose the names to search with.", [f"Mode: {MODE_NAME}"])
    step_bar(2)
    st.success(f"**{ss['compound']}**: {ss['scope']['why']}." + (" (Scope guard overridden.)" if ss["scope"].get("overridden") else ""))
    st.subheader("Which names should the agents search for?")
    st.caption(f"Every name this compound is known by in PubChem and ChEMBL ({len(found['names'])} after removing "
               "registry codes and catalogue entries). Generic and trade names are pre-ticked. Tick the ones you want, "
               "and add rows for names you know.")
    if "names_df" not in ss:
        ss["names_df"] = pd.DataFrame([{"Search": n["tick"], "Name": n["name"], "Source": n["source"]} for n in found["names"]])
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Tick all"):
        ss["names_df"] = ss["names_df"].assign(Search=True); ss.pop("ed_names", None); st.rerun()
    if c2.button("Untick all"):
        ss["names_df"] = ss["names_df"].assign(Search=False); ss.pop("ed_names", None); st.rerun()
    edited = st.data_editor(ss["names_df"], num_rows="dynamic", hide_index=True, width="stretch", key="ed_names", height=420,
                            column_config={"Search": st.column_config.CheckboxColumn(default=True),
                                           "Name": st.column_config.TextColumn(required=True),
                                           "Source": st.column_config.TextColumn(disabled=True, default="you")})
    chosen = [str(r["Name"]).strip() for _, r in edited.iterrows()
              if r.get("Search") is True and str(r.get("Name") or "").strip() not in ("", "None")]
    if ss["compound"].lower() not in [c.lower() for c in chosen]:
        chosen = [ss["compound"]] + chosen
    st.caption(f"{len(chosen)} names chosen ({ss['compound']} itself is always searched).")
    c1, c2 = st.columns([3, 1])
    if c1.button("Continue", type="primary", width="stretch"):
        ss["names"] = chosen
        st.rerun()
    if c2.button("Back", width="stretch"):
        reset("compound", "found", "scope", "names_df", "ed_names"); st.rerun()


# =====================================================================================================================
# Step 3: languages
# =====================================================================================================================
def step_languages():
    hero(f"Evidence Agent: {ss['compound']}", "Choose the languages to cover.", [f"Mode: {MODE_NAME}", f"{len(ss['names'])} names"])
    step_bar(3)
    if "langs" not in ss:
        with st.spinner("Finding which languages this compound's literature is written in (Europe PMC)…"):
            ss["langs"] = EA.detect_languages(ss["names"])
    st.subheader("Which languages should the agents cover?")
    st.caption("Found in Europe PMC for the names you chose, in alphabetical order. Non-English papers are searched and "
               "triaged, but only count as evidence once an expert translation arrives (the translation rule).")
    if not ss["langs"]:
        st.warning("Europe PMC didn't answer, so no languages could be detected. English is used.")
        ss["langs"] = [{"code": "eng", "name": "English", "records": None}]
    edited = st.data_editor(pd.DataFrame([{"Cover": True, "Language": l["name"], "Papers in Europe PMC": l["records"],
                                           "Code": l["code"]} for l in ss["langs"]]),
                            hide_index=True, width="stretch", key="ed_langs",
                            column_config={"Cover": st.column_config.CheckboxColumn(),
                                           "Language": st.column_config.TextColumn(disabled=True),
                                           "Papers in Europe PMC": st.column_config.NumberColumn(disabled=True),
                                           "Code": st.column_config.TextColumn(disabled=True)})
    chosen = [r["Code"] for _, r in edited.iterrows() if r["Cover"]]
    c1, c2 = st.columns([3, 1])
    if c1.button("Continue", type="primary", width="stretch", disabled=not chosen):
        ss["languages"] = chosen
        st.rerun()
    if c2.button("Back", width="stretch"):
        reset("names", "langs", "ed_langs"); st.rerun()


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
            with st.spinner("Checking the questions are about the compound's evidence…"):
                ss["qcheck"], ss["qtext"] = EA.check_questions(LLM, ss["compound"], ss["names"], qs), text
            st.rerun()
    if c2.button("Back", width="stretch"):
        reset("languages", "qcheck"); st.rerun()
    if "qcheck" in ss:
        for q in [q for q in ss["qcheck"] if not q["on_topic"]]:
            st.error(f"**Out of scope:** “{q['text']}”. {q['why'] or 'It does not look like a question about the compound.'}")
            q["override"] = st.checkbox("Keep it anyway (override)", key=f"ovr_{q['key']}")
        keep = [q for q in ss["qcheck"] if q["on_topic"] or q.get("override")]
        if keep:
            st.success(f"{len(keep)} question(s) ready.")
            if st.button("Continue", type="primary"):
                ss["questions"] = keep
                st.rerun()


# =====================================================================================================================
# Step 5: run, with live progress
# =====================================================================================================================
def step_run_setup():
    hero(f"Evidence Agent: {ss['compound']}", "Ready to run the agents.",
         [f"Mode: {MODE_NAME}", f"{len(ss['names'])} names", f"{len(ss['languages'])} languages", f"{len(ss['questions'])} questions"])
    step_bar(5)
    st.markdown("**Names:** " + ", ".join(ss["names"]) + "  \n**Languages:** " +
                ", ".join(EA.lang_name(c) for c in ss["languages"]) + "  \n**Questions:**\n" +
                "\n".join(f"- {q['text']}" + (" *(scope guard overridden)*" if q.get("override") else "") for q in ss["questions"]))
    c1, c2 = st.columns(2)
    read_cap = c1.slider("Papers to read in depth", 2, 12, 6, help="One model request each.")
    triage_cap = c2.slider("Papers to triage", 20, 80, 40, step=10, help="About one model request per 10 papers.")
    c1, c2 = st.columns([3, 1])
    if c1.button("Run the agents", type="primary", width="stretch"):
        setup_calls = list(LLM.calls)
        run = EA.Run(ss["compound"], ss["names"], ss["languages"], ss["questions"], ss["mode"], ss["scope"],
                     settings={"read_cap": read_cap, "triage_cap": triage_cap,
                               "contact_email": os.environ.get("CONTACT_EMAIL", "")}, llm=EA.LLM(ss["mode"]))
        run.state["calls"][:0] = setup_calls
        run.meta["setup"] = {"names_offered": len(ss["found"]["names"]), "languages_found": ss["langs"]}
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
        st.markdown("**Library requests** (papers with no free copy). Approve the ones you want requested.")
        for o in [o for o in S["outbox"] if o["status"].startswith("AWAITING")]:
            c1, c2, c3 = st.columns([6, 1, 1])
            c1.caption(o["citation"][:220])
            if c2.button("Approve", key=f"ap_{o['record']}"):
                run.approve_request(o["record"]); st.rerun()
            if c3.button("Decline", key=f"de_{o['record']}"):
                run.approve_request(o["record"], False); st.rerun()
        st.dataframe(pd.DataFrame([{"Citation": o["citation"][:160], "Why": o["reason"], "Status": o["status"]}
                                   for o in S["outbox"]], columns=["Citation", "Why", "Status"]), width="stretch", hide_index=True)
        st.markdown("**Expert-translation queue** (machine gists are for triage only, never evidence)")
        st.dataframe(pd.DataFrame([{"Language": q["language"], "Citation": q["citation"][:160],
                                    "Gist (machine)": q.get("gist (machine, triage only)") or "", "Status": q["status"]}
                                   for q in S["translation_queue"]], columns=["Language", "Citation", "Gist (machine)", "Status"]),
                     width="stretch", hide_index=True)
        st.markdown("**A copy arrived?** Upload it and the paper is read and checked.")
        waiting = {o["record"]: o["citation"] for o in S["outbox"] if o["status"].startswith("APPROVED")}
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
            st.caption("Nothing is waiting: approve a library request first, or wait for a translation.")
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
        st.dataframe(pd.DataFrame([{"Measure": k.replace("_", " "), "Value": ", ".join(v) if isinstance(v, list) else str(v)}
                                   for k, v in summ.items()]), width="stretch", hide_index=True)
        st.markdown("**Eras** (from the compound's own publication record): " + ", ".join(e[2] for e in run.meta.get("eras", [])))
        cov = (S["coverage"] or [{}])[-1].get("table")
        if cov:
            st.markdown("**Coverage of the pool** (papers per era and language)")
            st.dataframe(pd.DataFrame(cov).T.rename(columns=EA.lang_name), width="stretch")
        ot = run.meta.get("off_target") or {}
        st.markdown(f"**Off-target uses detected:** {', '.join(ot.get('uses') or []) or 'none'}"
                    + (f" (words that lower a paper's triage score: {', '.join(ot['words'])})" if ot.get("words") else ""))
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
