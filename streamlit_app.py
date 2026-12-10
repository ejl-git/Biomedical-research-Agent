"""Drug Evidence Agent: Streamlit front end (works for any drug).

The agents (Scope guard, Scout, Triage, Librarian, Reader, Sceptic, Briefing, Investigator) live in agent_core.py,
taken from the Colab notebook (drug_evidence_agent_v4_2.ipynb). This file is only the interface. Flow:
  1. choose the model mode (Development: Gemini Flash-Lite, or Final: Gemma 4). Nothing else runs until you choose.
  2. type a drug (and optionally edit the brief's questions); the scope guard refuses things that aren't drugs
  3. confirm or edit the drug's names (PubChem synonyms, checked against Europe PMC)
  4. ask questions
Secrets (Streamlit Cloud: App settings -> Secrets):
  GOOGLE_API_KEY = "..."      required, your Google AI Studio key (used by both modes)
  CONTACT_EMAIL = "..."       optional, sent to Unpaywall when looking for free full texts
"""
import io, os, json, time, threading, contextlib, html as _h
import streamlit as st

st.set_page_config(page_title="Drug Evidence Agent", page_icon="💊", layout="wide")

# Secrets -> environment, before the agent code reads them
for k in ("GOOGLE_API_KEY", "CONTACT_EMAIL"):
    try:
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
    except Exception:
        pass

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 1.6rem;}
#hero {background: linear-gradient(120deg, #0f3d56 0%, #14706f 100%); color: #fff; border-radius: 14px; padding: 26px 30px; margin-bottom: 8px;}
#hero h1 {margin: 0 0 6px; font-size: 30px; font-weight: 700; color: #fff; padding: 0;}
#hero p {margin: 0; opacity: .92; font-size: 15.5px; color: #fff;}
.chips {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); padding: 4px 12px; border-radius: 999px; font-size: 12.5px; color: #fff;}
.hint {color: #5b6b73; font-size: 13.5px; background: #eef6f6; border: 1px solid #d5e8e8; border-radius: 10px; padding: 12px 14px;}
.modecard {border: 1px solid #d5e8e8; border-radius: 12px; padding: 16px 18px; background: #f7fbfb; min-height: 150px;}
.modecard h3 {margin: 0 0 6px; font-size: 19px;}
.modecard p {margin: 4px 0; color: #44535a; font-size: 14px;}
#MainMenu, footer {visibility: hidden;}
div[data-testid="stTabs"] button p {font-size: 15px;}
</style>""", unsafe_allow_html=True)

ss = st.session_state
SETUP_KEYS = ("scope", "templates", "suggested")


def hero(title, text, chips=()):
    st.markdown(f'<div id="hero"><h1>{_h.escape(title)}</h1><p>{_h.escape(text)}</p>'
                + ('<div class="chips">' + "".join(f'<span class="chip">{_h.escape(c)}</span>' for c in chips) + '</div>'
                   if chips else "") + '</div>', unsafe_allow_html=True)


# =====================================================================================================================
# Step 1: model mode. Nothing else (not even the agent code) runs until one is chosen.
# =====================================================================================================================
MODES = {"dev": ("Development", "Gemini Flash-Lite", "Fast, with a far higher free daily limit. Use it while building "
                 "and testing. Falls back to Gemini Flash if Flash-Lite is busy."),
         "final": ("Final", "Gemma 4", "The model for the run you submit. Slower, with a lower free limit. "
                   "Falls back to the smaller Gemma 4 model if the larger one is busy.")}

if "mode" not in ss:
    hero("Drug Evidence Agent", "A team of AI agents that reviews the published evidence on a drug: it searches, "
         "fetches and reads papers, and checks every quote and number against the source.")
    st.subheader("Step 1: choose the model mode")
    st.caption("Both modes run the same agents and checks; only the model that answers changes. "
               "You can switch later from the sidebar.")
    cols = st.columns(2, gap="large")
    for col, (mode, (name, model, blurb)) in zip(cols, MODES.items()):
        with col:
            st.markdown(f'<div class="modecard"><h3>{name}: {model}</h3><p>{_h.escape(blurb)}</p></div>',
                        unsafe_allow_html=True)
            if st.button(f"Run in {name} mode", key=f"mode_{mode}", type="primary" if mode == "dev" else "secondary",
                         width="stretch"):
                ss["mode"] = mode
                if "cfg" in ss:
                    ss["cfg"]["mode"] = mode       # keep the drug; its run in this mode is opened (or created)
                st.rerun()
    st.stop()

# ---- a mode is chosen: load the agents ----
import pandas as pd
import agent_core as A

assert set(MODES) == set(A.MODEL_SETS), "the app's modes must match agent_core.MODEL_SETS"
with A.LOCK:
    A.set_mode(ss["mode"])
MODE_NAME = f"{MODES[ss['mode']][0]} ({MODES[ss['mode']][1]})"

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("No GOOGLE_API_KEY found. Add it under App settings → Secrets, then reboot the app.")
    st.stop()

with st.sidebar:
    st.markdown(f"**Model mode:** {MODE_NAME}")
    st.caption(" → ".join(A.MODEL_SETS[ss["mode"]]))
    if st.button("Change model mode", width="stretch"):
        ss.pop("mode")
        st.rerun()
    if "cfg" in ss:
        st.markdown(f"**Drug:** {ss['cfg']['drug']}")
        st.caption("Names searched: " + ", ".join(ss["cfg"]["names"]))
    if "cfg" in ss or "scope" in ss:
        if st.button("Start over with another drug", width="stretch"):
            for k in SETUP_KEYS + ("cfg", "last", "force_q"):
                ss.pop(k, None)
            st.rerun()


# =====================================================================================================================
# Step 2: the drug (and the brief's questions), then the scope guard
# =====================================================================================================================
def drug_form():
    hero("Drug Evidence Agent", "Type the drug or compound you want the evidence on. Old, obscure and investigational "
         "compounds are fine; things that aren't drugs are refused.", [f"Mode: {MODE_NAME}"])
    st.subheader("Step 2: which drug?")
    with st.form("drug"):
        drug = st.text_input("Drug or compound name", placeholder="e.g. hymecromone, metformin, thalidomide")
        with st.expander("The brief: the questions the evidence is organised around (edit if you like)"):
            st.caption("{DRUG} is replaced with the drug's name. Clear a box to leave that question out.")
            q_ae = st.text_input("Adverse events", value=A.QUESTION_TEMPLATES["adverse_events"])
            q_dose = st.text_input("Dosing", value=A.QUESTION_TEMPLATES["dosing"])
            extra = st.text_area("Other lines of enquiry (one question per line)", height=90,
                                 placeholder="e.g. What is known about the pharmacokinetics of {DRUG} in children?")
        go = st.form_submit_button("Check this drug", type="primary")
    if not go:
        return
    if not drug.strip():
        st.warning("Type a drug name first.")
        return
    templates = {k: v.strip() for k, v in (("adverse_events", q_ae), ("dosing", q_dose)) if v.strip()}
    for i, line in enumerate([l.strip() for l in extra.splitlines() if l.strip()], 1):
        templates[f"enquiry_{i}"] = line
    if not templates:
        st.warning("Keep at least one question in the brief.")
        return
    with st.spinner("Scope check: looking the name up in PubChem and ChEMBL, and asking the model…"):
        try:
            scope = A.check_scope(drug, templates)
        except Exception as e:
            st.error(f"The scope check failed: {e}")
            return
    ss["scope"], ss["templates"] = scope, templates
    ss.pop("suggested", None)
    st.rerun()


def scope_step():
    scope = ss["scope"]
    hero(f"Drug Evidence Agent: {scope['drug']}", "Checking the drug, then confirming the names to search with.",
         [f"Mode: {MODE_NAME}"])
    if scope["refusals"] and not scope.get("overridden"):
        st.error("**Out of scope.** This tool only reviews the published evidence on drugs and pharmaceutical "
                 "compounds, and only answers questions about that evidence.\n\n"
                 + "\n".join(f"- {m}" for m in scope["refusals"]))
        c1, c2 = st.columns(2)
        if c1.button("Try a different drug or question", type="primary", width="stretch"):
            ss.pop("scope"); st.rerun()
        if c2.button("Override: I'm sure this is in scope", width="stretch"):
            A.override_scope(scope)
            st.rerun()
        st.caption("Overrides are saved with the run, so the report shows that a reviewer let it through.")
        st.stop()
    if scope.get("overridden"):
        st.warning("The scope guard refused this, and you overrode it: " + " ".join(scope["refusals"]))
    else:
        st.success(f"**{scope['drug']}** is in scope: {scope['drug_why']}.")
    new_lines = {k: c for k, c in scope["question_checks"].items() if k not in A.BASE_QUESTION_KEYWORDS}
    if new_lines:
        with st.expander("Search help for your other lines of enquiry"):
            for k, c in new_lines.items():
                st.markdown(f"**{scope['questions'][k]}**  \nkeywords: {', '.join(c['keywords']) or '-'}  \n"
                            f"search terms: {', '.join(c['search_terms']) or '-'}")

    # ---- Step 3: names ----
    st.subheader("Step 3: confirm the names to search with")
    if "suggested" not in ss:
        with st.spinner("Finding the drug's other names: PubChem synonyms, each checked against Europe PMC…"):
            try:
                ss["suggested"] = A.suggest_names(scope)
            except Exception as e:
                st.error(f"Looking up names failed ({e}). You can still type names below.")
                ss["suggested"] = ([scope["drug"]], {scope["drug"]: "drug"}, {"fallback": str(e)})
    names, sources, info = ss["suggested"]
    if info.get("fallback"):
        st.info(f"{info['fallback']}. Add any names you know below.")
    elif info.get("pubchem_raw"):
        st.caption(f"PubChem listed {info['pubchem_raw']} synonyms; {info['pubchem_candidates']} looked like names after "
                   "removing codes, and names no paper uses were dropped. "
                   + ("The model picked the useful ones." if info.get("used_model") else "The most-cited were kept."))
    st.caption("Untick names that are wrong or ambiguous, and add rows for names you know (trade names, other "
               f"languages). {scope['drug']} itself is always searched.")
    edited = st.data_editor(
        pd.DataFrame([{"Use": True, "Name": n, "Where it came from": sources.get(n, "?")} for n in names]),
        num_rows="dynamic", hide_index=True, width="stretch", key="names_editor",
        column_config={"Use": st.column_config.CheckboxColumn(default=True),
                       "Name": st.column_config.TextColumn(required=True),
                       "Where it came from": st.column_config.TextColumn(disabled=True, default="you")})
    c1, c2 = st.columns([3, 1])
    if c1.button("Confirm names and start", type="primary", width="stretch"):
        keep = [str(r["Name"]).strip() for _, r in edited.iterrows()
                if r.get("Use") is not False and str(r.get("Name") or "").strip() and str(r["Name"]) != "None"]
        with A.LOCK:
            A.set_mode(ss["mode"])
            A.start_run(keep, {n: sources.get(n, "you") for n in keep}, info, scope=scope)
            ss["cfg"] = A.config()
        for k in SETUP_KEYS:
            ss.pop(k, None)
        st.rerun()
    if c2.button("Back", width="stretch"):
        ss.pop("scope"); st.rerun()


if "cfg" not in ss:
    if "scope" not in ss:
        drug_form()
    else:
        scope_step()
    st.stop()


# =====================================================================================================================
# Step 4: the agents, for the confirmed drug
# =====================================================================================================================
ss["cfg"]["mode"] = ss["mode"]
with A.LOCK:
    A.activate(ss["cfg"])
CFG = ss["cfg"]
DRUG = CFG["drug"]


def main_hero():
    led = A.STATE["ledger"].values()
    hero(f"Drug Evidence Agent: {DRUG}",
         f"Ask anything about {DRUG}. A team of AI agents answers from checked evidence, and searches, fetches and reads "
         "new papers when it needs to. Every quote and number is verified against the source.",
         [f"Mode: {MODE_NAME}", f"Model: {A.CURRENT['model']}", f"{len(A.STATE['records'])} papers in pool",
          f"{sum(f['status'] == 'verified' for f in led)} verified facts",
          f"{sum(not a.get('refused') for a in A.STATE.get('asks', []))} questions answered"])


def show_html(markup):
    """Render the agent's HTML cards (they carry their own inline styles)."""
    st.markdown(markup, unsafe_allow_html=True)


STEP_LABELS = [("investigator: plan", "Understanding the question"), ("Refused by the scope guard", "Scope guard: refused"),
               ("investigator: answer", "Checking the evidence we already have"),
               ("search_europepmc", "Searching Europe PMC"), ("get_references", "Following reference lists"),
               ("investigator: triage", "Triaging new papers"), ("investigator: read", "Reading a paper"),
               ("Google's servers are busy", "Model busy, retrying")]


class _Tee(io.TextIOBase):
    def __init__(self): self.buf = []
    def write(self, s): self.buf.append(s); return len(s)
    def text(self): return "".join(self.buf)


def run_question(question, search, max_new, force=False):
    tee, result, cfg = _Tee(), {}, dict(CFG)
    def work():
        with A.LOCK, contextlib.redirect_stdout(tee):
            try:
                A.activate(cfg)
                result["entry"] = A.ask(question, max_new_papers=int(max_new), search=bool(search), show=False, force=force)
            except Exception as e:
                result["error"] = str(e)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    with st.status("The agents are working…", expanded=True) as box:
        shown = []
        while True:
            alive = t.is_alive()
            log = tee.text()
            for key, label in STEP_LABELS:
                if key in log and label not in shown:
                    shown.append(label); st.write(f"• {label}")
            if not alive:
                break
            time.sleep(0.8)
        failed = "error" in result
        box.update(label="Something went wrong" if failed else "Done", state="error" if failed else "complete",
                   expanded=False)
    ss["last"] = {"entry": result.get("entry"), "error": result.get("error"), "log": log, "question": question,
                  "search": search, "max_new": max_new}


hero_slot = st.empty()
with hero_slot.container():
    main_hero()

tab_ask, tab_brief, tab_ev, tab_lib, tab_past, tab_how = st.tabs(
    ["Ask", "Briefing", "Evidence", "Library", "Past questions", "How it works"])

with tab_ask:
    left, right = st.columns([3, 4], gap="large")
    with left:
        if "q" not in ss:
            ss["q"] = ""
        st.markdown("**Try an example**")
        for i, ex in enumerate(A.EXAMPLE_QUESTIONS):
            if st.button(ex, key=f"ex{i}", width="stretch"):
                ss["q"] = ex
        with st.form("ask"):
            question = st.text_area("Your question", key="q", height=110,
                                    placeholder=f"e.g. {A.EXAMPLE_QUESTIONS[0]}")
            c1, c2 = st.columns(2)
            search = c1.checkbox("Search for new papers if needed", value=True)
            max_new = c2.slider("Max new papers to read", 1, 5, 3)
            go = st.form_submit_button("Ask the agents", type="primary", width="stretch")
    with right:
        forced = ss.pop("force_q", None)
        if forced:
            run_question(forced["question"], forced["search"], forced["max_new"], force=True)
            with hero_slot.container():
                main_hero()
        elif go and question.strip():
            run_question(question.strip(), search, max_new)
            with hero_slot.container():
                main_hero()
        elif go:
            st.warning("Type a question first.")
        last = ss.get("last")
        if last and last.get("entry"):
            show_html(A.answer_html(last["entry"]))
            if last["entry"].get("refused"):
                st.caption(f"The scope guard keeps this tool on {DRUG} and its evidence, so off-topic questions are "
                           "refused before anything is searched. If the question really is about the drug, override it:")
                if st.button("Ask anyway (override the scope guard)"):
                    ss["force_q"] = {k: last[k] for k in ("question", "search", "max_new")}
                    st.rerun()
        elif last and last.get("error"):
            st.error(last["error"])
        else:
            st.markdown('<div class="hint">Answers appear here, with sources and the quotes behind them.</div>',
                        unsafe_allow_html=True)
        if last:
            with st.expander("What the agents did"):
                st.code(last["log"][-8000:] or "(no log)", language=None)

with tab_brief:
    if A.STATE.get("briefing"):
        show_html(A.render_briefing()[0])
    else:
        st.info(f"No briefing for {DRUG} yet. The briefing comes from the full pipeline in the Colab notebook: run it "
                "with the same drug, then upload its state.json in the How it works tab.")

with tab_ev:
    st.caption("Every fact the Reader recorded, with its status after the Sceptic's checks. "
               "* = second-hand (reported from another study).")
    rows = [{"Status": f["status"], "Question": f["question"], "Fact": f["fact"] + (" *" if f.get("secondary") else ""),
             "Year": A.STATE["records"][f["paper"]]["year"], "Paper": A.STATE["records"][f["paper"]]["title"][:90],
             "Read from": f["read_from"]} for f in A.STATE["ledger"].values()]
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No evidence yet. Ask a question, or upload a state.json.")

with tab_lib:
    st.markdown("**Papers read**")
    st.dataframe(pd.DataFrame([{"Year": A.STATE["records"][r]["year"], "Paper": A.STATE["records"][r]["title"][:110],
                                "Read from": A.reading_level(A.STATE["records"][r])} for r in A.STATE["read"]],
                              columns=["Year", "Paper", "Read from"]), width="stretch", hide_index=True)
    st.markdown("**Library requests**")
    st.dataframe(pd.DataFrame([{"Citation": q["citation"][:160], "Why": q["reason"], "Status": q["status"]}
                               for q in A.STATE["outbox"]], columns=["Citation", "Why", "Status"]),
                 width="stretch", hide_index=True)
    st.markdown("**Expert-translation queue**")
    st.dataframe(pd.DataFrame([{"Language": q["language"], "Citation": q["citation"][:160], "Status": q["status"]}
                               for q in A.STATE["translation_queue"]], columns=["Language", "Citation", "Status"]),
                 width="stretch", hide_index=True)

with tab_past:
    asks = A.STATE.get("asks", [])
    if asks:
        for a in reversed(asks):
            show_html(A.answer_html(a)); st.write("")
    else:
        st.info("No questions yet.")

with tab_how:
    st.markdown("""
### How it works
| Agent | What it does | Model or code |
|---|---|---|
| **Scope guard** | Checks the drug is real (PubChem, ChEMBL, or the model's judgement) and that each question is about its evidence; refuses anything else unless you override | code + model |
| **Names** | Finds the drug's other names (PubChem synonyms, codes removed, each checked against Europe PMC); you confirm the list | code + model |
| **Scout** | Sweeps Europe PMC for every era in English and other languages; follows reference lists | code + agent |
| **Triage agent** | Skims titles and abstracts like a reviewer: which questions could this paper answer? | model |
| **Librarian** | Fetches free legal copies (Europe PMC, Unpaywall); drafts library requests; queues non-English papers for expert translation | code |
| **Reader** | Reads one paper at a time and records facts, each with a copied quote, and says whether the result is the paper's own | model |
| **Sceptic** | Code checks every quote (70% word match), dose number and mg/day calculation, and flags second-hand results; the agent looks for duplicates and conflicts | code + model |
| **Investigator** | Answers your free-text questions from checked evidence; searches and reads more when needed | model + code |

**Safeguards.** Answers may only cite checked facts and papers, and every number in an answer must appear in its sources.
"High confidence" in a briefing needs a verified, first-hand, controlled human study read beyond the abstract, with at
least 20 participants.

**Translation rule.** Machine translation is used only to decide what is worth translating. A non-English paper becomes
evidence only once an expert translation is added, because mistranslation is a safety risk in drug development.
""")
    st.markdown("#### This run")
    scope = CFG.get("scope") or {}
    st.markdown(f"**Drug:** {DRUG}  \n**Scope check:** {scope.get('drug_why', 'not run')}"
                + (" (overridden by the reviewer)" if scope.get("overridden") else "")
                + "  \n**Brief:** " + " · ".join(CFG["templates"].values()))
    st.dataframe(pd.DataFrame([{"Name": n, "Where it came from": CFG["sources"].get(n, "?")} for n in CFG["names"]]),
                 width="stretch", hide_index=True)
    st.caption(f"Running in {MODE_NAME} mode ({', '.join(A.MODELS)}). Evidence loaded from: "
               f"{A.LOADED_FROM or 'nothing yet (fresh start)'}.")
    st.markdown("#### Save or load a run")
    st.caption("The free host forgets new answers when the app restarts. Download the run to keep it, and upload it to "
               "carry on. A run belongs to one drug.")
    with A.LOCK:
        A.save_state()
        run_json = json.dumps(A.STATE, indent=1, default=str)
    st.download_button("Download this run (state.json)", data=run_json, file_name=f"{A.RUN_NAME}_{ss['mode']}_state.json",
                       mime="application/json")
    up = st.file_uploader(f"Load a run for {DRUG} (state.json from Colab or an earlier download)", type=["json"])
    if up is not None and ss.get("loaded") != up.file_id:
        try:
            with A.LOCK:
                note = A.load_run_data(json.load(up))
            ss["loaded"] = up.file_id
            ss["load_note"] = note
            st.rerun()
        except Exception as e:
            st.error(f"That file can't be loaded: {e}.")
    if "load_note" in ss:
        st.success("Run loaded. " + ss.pop("load_note"))
