"""Hymecromone Evidence Agent: Streamlit front end.

The agents (Scout, Triage, Librarian, Reader, Sceptic, Briefing, Investigator) live in agent_core.py, taken from the
Colab notebook. This file is only the interface. Secrets (Streamlit Cloud: App settings -> Secrets):
  GOOGLE_API_KEY = "..."      required, your Google AI Studio key
  MODEL_MODE = "dev"          optional: "dev" = Gemini Flash-Lite (default), "final" = Gemma 4
"""
import io, os, json, time, threading, contextlib, html as _h
import streamlit as st

st.set_page_config(page_title="Hymecromone Evidence Agent", page_icon="💊", layout="wide")

# Secrets -> environment, before the agent code reads them
for k in ("GOOGLE_API_KEY", "MODEL_MODE", "CONTACT_EMAIL"):
    try:
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = str(st.secrets[k])
    except Exception:
        pass

import pandas as pd
import agent_core as A

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 1.6rem;}
#hero {background: linear-gradient(120deg, #0f3d56 0%, #14706f 100%); color: #fff; border-radius: 14px; padding: 26px 30px; margin-bottom: 8px;}
#hero h1 {margin: 0 0 6px; font-size: 30px; font-weight: 700; color: #fff; padding: 0;}
#hero p {margin: 0; opacity: .92; font-size: 15.5px; color: #fff;}
.chips {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); padding: 4px 12px; border-radius: 999px; font-size: 12.5px; color: #fff;}
.hint {color: #5b6b73; font-size: 13.5px; background: #eef6f6; border: 1px solid #d5e8e8; border-radius: 10px; padding: 12px 14px;}
#MainMenu, footer {visibility: hidden;}
div[data-testid="stTabs"] button p {font-size: 15px;}
</style>""", unsafe_allow_html=True)

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("No GOOGLE_API_KEY found. Add it under App settings → Secrets, then reboot the app.")

def hero():
    led = A.STATE["ledger"].values()
    chips = [f"Model: {A.CURRENT['model']}", f"{len(A.STATE['records'])} papers in pool",
             f"{sum(f['status'] == 'verified' for f in led)} verified facts",
             f"{len(A.STATE.get('asks', []))} questions answered"]
    st.markdown('<div id="hero"><h1>Hymecromone Evidence Agent</h1>'
                '<p>Ask anything about hymecromone. A team of AI agents answers from checked evidence, and searches, '
                'fetches and reads new papers when it needs to. Every quote and number is verified against the source.</p>'
                '<div class="chips">' + "".join(f'<span class="chip">{_h.escape(c)}</span>' for c in chips) + '</div></div>',
                unsafe_allow_html=True)

def show_html(markup, height=None):
    """Render the agent's HTML cards (they carry their own inline styles)."""
    st.markdown(markup, unsafe_allow_html=True)

STEP_LABELS = [("investigator: plan", "Understanding the question"), ("investigator: answer", "Checking the evidence we already have"),
               ("search_europepmc", "Searching Europe PMC"), ("get_references", "Following reference lists"),
               ("investigator: triage", "Triaging new papers"), ("investigator: read", "Reading a paper"),
               ("Google's servers are busy", "Model busy, retrying")]

class _Tee(io.TextIOBase):
    def __init__(self): self.buf = []
    def write(self, s): self.buf.append(s); return len(s)
    def text(self): return "".join(self.buf)

LOCK = threading.Lock()

def run_question(question, search, max_new):
    tee, result = _Tee(), {}
    def work():
        with LOCK, contextlib.redirect_stdout(tee):
            try:
                result["entry"] = A.ask(question, max_new_papers=int(max_new), search=bool(search), show=False)
            except Exception as e:
                result["error"] = str(e)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    with st.status("The agents are working…", expanded=True) as box:
        shown = []
        while t.is_alive():
            log = tee.text()
            for key, label in STEP_LABELS:
                if key in log and label not in shown:
                    shown.append(label); st.write(f"• {label}")
            time.sleep(0.8)
        log = tee.text()
        for key, label in STEP_LABELS:
            if key in log and label not in shown:
                shown.append(label); st.write(f"• {label}")
        box.update(label="Something went wrong" if "error" in result else "Done", state="error" if "error" in result else "complete",
                   expanded=False)
    st.session_state["last"] = {"entry": result.get("entry"), "error": result.get("error"), "log": log}

EXAMPLES = ["Has hymecromone been given to children, and at what dose?",
            "What is the highest daily dose given to people, and in which study?",
            "Were liver problems reported in any of the older Italian or French studies?",
            "What side effects were seen in the COVID-19 trials?"]

hero_slot = st.empty()
with hero_slot.container():
    hero()

tab_ask, tab_brief, tab_ev, tab_lib, tab_past, tab_how = st.tabs(
    ["Ask", "Briefing", "Evidence", "Library", "Past questions", "How it works"])

with tab_ask:
    left, right = st.columns([3, 4], gap="large")
    with left:
        if "q" not in st.session_state:
            st.session_state["q"] = ""
        st.markdown("**Try an example**")
        for i, ex in enumerate(EXAMPLES):
            if st.button(ex, key=f"ex{i}", width="stretch"):
                st.session_state["q"] = ex
        with st.form("ask"):
            question = st.text_area("Your question", key="q", height=110,
                                    placeholder="e.g. Has hymecromone been given to children, and at what dose?")
            c1, c2 = st.columns(2)
            search = c1.checkbox("Search for new papers if needed", value=True)
            max_new = c2.slider("Max new papers to read", 1, 5, 3)
            go = st.form_submit_button("Ask the agents", type="primary", width="stretch")
    with right:
        if go and question.strip():
            run_question(question.strip(), search, max_new)
            with hero_slot.container():
                hero()
        elif go:
            st.warning("Type a question first.")
        last = st.session_state.get("last")
        if last and last.get("entry"):
            show_html(A.answer_html(last["entry"]))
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
        st.info("No briefing here yet. Upload the state.json from your Colab run in the How it works tab.")

with tab_ev:
    st.caption("Every fact the Reader recorded, with its status after the Sceptic's checks.")
    rows = [{"Status": f["status"], "Question": f["question"], "Fact": f["fact"],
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
| **Scout** | Sweeps Europe PMC for every era (1950s to COVID) in English and other languages; follows reference lists | code + agent |
| **Triage agent** | Skims titles and abstracts like a reviewer: which questions could this paper answer? | model |
| **Librarian** | Fetches free legal copies (Europe PMC, Unpaywall); drafts library requests; queues non-English papers for expert translation | code |
| **Reader** | Reads one paper at a time and records facts, each with a copied quote | model |
| **Sceptic** | Code checks every quote (70% word match), dose number and mg/day calculation; the agent looks for duplicates and conflicts | code + model |
| **Investigator** | Answers your free-text questions from checked evidence; searches and reads more when needed | model + code |

**Safeguards.** Answers may only cite checked facts and papers, and every number in an answer must appear in its sources.

**Translation rule.** Machine translation is used only to decide what is worth translating. A non-English paper becomes
evidence only once an expert translation is added, because mistranslation is a safety risk in drug development.
""")
    st.caption(f"Running in {A.MODEL_MODE} mode ({', '.join(A.MODELS)}). Evidence loaded from: "
               f"{A.LOADED_FROM or 'nothing yet (fresh start)'}.")
    st.markdown("#### Save or load a run")
    st.caption("The free host forgets new answers when the app restarts. Download the run to keep it, and upload it to carry on.")
    A.save_state()
    st.download_button("Download this run (state.json)", data=json.dumps(A.STATE, indent=1, default=str),
                       file_name="state.json", mime="application/json")
    up = st.file_uploader("Load a run (state.json from Colab or an earlier download)", type=["json"])
    if up is not None and st.session_state.get("loaded") != up.file_id:
        try:
            data = json.load(up)
            assert isinstance(data, dict) and "ledger" in data and "records" in data
            data.setdefault("asks", [])
            A.STATE.clear(); A.STATE.update(data); A.save_state()
            st.session_state["loaded"] = up.file_id
            st.success("Run loaded.")
            st.rerun()
        except Exception as e:
            st.error(f"That file doesn't look like a run file: {e}")
