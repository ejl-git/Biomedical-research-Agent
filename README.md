# Biomedical Research Agent

A team of AI agents that reviews the published evidence on any drug: it searches Europe PMC, fetches free legal
copies, reads papers, and checks every quote and number against its source. It is the Streamlit version of the Colab
notebook `drug_evidence_agent_v4_2.ipynb`.

## Files
- `streamlit_app.py`: the interface only.
- `agent_core.py`: the agents and checks, taken from the notebook (v4.2). Keep the two in sync: a change to an agent in
  the notebook should be copied here (each section names its notebook cell).
- `requirements.txt`: what Streamlit Community Cloud installs.

## How the app runs
1. **Model mode first.** Development (Gemini Flash-Lite) or Final (Gemma 4). Nothing else runs, and the agent code
   isn't even loaded, until you choose. Both modes use the same code; only the model changes. Switch any time from the
   sidebar.
2. **Drug.** Type any drug or compound, and optionally edit the brief's questions or add other lines of enquiry.
3. **Scope guard.** The drug must be in PubChem or ChEMBL, or the model must judge it a real drug or compound, and each
   question must be about its evidence. Things like "french fries" or "race car drivers" are refused with a clear
   message. You can override a refusal, and the override is saved with the run.
4. **Names.** PubChem synonyms, with codes and catalogue numbers removed by code, each checked against Europe PMC, then
   picked by the model. You confirm or edit the list before anything is searched.
5. **Ask.** The Investigator answers from checked evidence and searches for more when needed. Off-topic questions are
   refused before any search, with an "Ask anyway" override.

Each drug and mode has its own saved run (`run/<drug>_v4_<mode>/state.json`). The free host forgets runs when it
restarts, so download the run from the How it works tab and upload it later to carry on. A run from the Colab notebook
can be uploaded too, if it is for the same drug.

## Secrets (App settings → Secrets)
```toml
GOOGLE_API_KEY = "..."   # required: Google AI Studio key (both modes use it)
CONTACT_EMAIL = "..."    # optional: sent to Unpaywall when looking for free full texts
```
`MODEL_MODE` is no longer used: the mode is chosen in the app.
