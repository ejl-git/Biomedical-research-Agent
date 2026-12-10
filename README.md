# Biomedical Research Agent

A team of AI agents that reviews the published evidence on any drug or compound for a client. Code does the searching
(Europe PMC, PubChem, ChEMBL, Unpaywall); the model gets small, single tasks that return short JSON; every quote and
number the model reports is checked by code against its source.

Nothing in the code, prompts or notebook is specific to any drug. Names, languages and eras all come from each
compound's own registry entries and literature.

## Files
- `streamlit_app.py`: the client app (the main product).
- `evidence_agent/`: the shared package that both the app and the notebook use.
  - `names.py` names from PubChem and ChEMBL; `literature.py` languages and eras from Europe PMC;
    `scope.py` scope guard; `pipeline.py` the agents (Scout, Triage, Librarian, Reader, Sceptic, Briefer,
    Investigator); `render.py` tables and briefing; `llm.py` model modes; `net.py` parallel calls with time limits.
- `notebooks/evidence_agent_v5.ipynb`: thin developer view of the same pipeline (Colab).
- `tests/`: offline tests with a made-up compound and mocked network and model. Run `python3 tests/test_offline.py`
  and `python3 tests/test_app.py`.

## Agents
The **Planner** runs first and owns everything that shapes a run: the scope guard, the names (three-layer cleanup),
the languages and each question's scope (population, years, study types, what counts as the answer, assumptions,
ambiguities), which the client confirms. The Scout, Triage agent, Librarian, Reader, Sceptic, Briefing and
Investigator then work within that confirmed scope. Confidence is set by stated criteria, GRADE-style, for
whatever population is in scope, and the briefing shows them as a met / unmet checklist under each answer: it starts
high with a controlled study, moderate with two or more independent studies, otherwise low, and drops one level for
each unmet criterion among sample size (people 20, animals 10; "not reported" counts as unknown, not a failure),
consistency, directness (first-hand) and reading beyond the abstract.

## What the client sees
0. **Model mode.** Development (Gemini Flash-Lite) or Final (Gemma 4). Nothing else loads until a mode is chosen.
1. **Compound.** Any single, defined drug or compound. Rule: the name must resolve to a defined compound with a
   structure in PubChem (a CID with an InChIKey, not only a substance record), or to a molecule of a known type in
   ChEMBL (small molecules and biologics such as proteins and antibodies). No model judgement and no allow or deny
   lists. Mixtures, extracts and foods are refused with the reason, and the model suggests defined constituents to
   search instead. A name neither database knows is refused ("check the spelling"); if the databases don't answer
   the app says so and asks you to try again. Every refusal has an override, saved with the run, and the rule
   applied is shown in the setup and the briefing.
2. **Names.** Every known name from PubChem and ChEMBL. Code drops registry codes and merges duplicate spellings; one
   model request sorts the rest into generic, trade, other-language, chemical (one shown, variants folded away),
   abbreviation, research code, related substance and excluded (catalogue labels and other junk, hidden but
   restorable). Generic, trade and other-language names are pre-ticked. The client can add names.
3. **Languages.** The languages the compound's literature is written in, found from Europe PMC (codes for the same
   language merged), alphabetically. None are ticked; Tick all / Untick all.
4. **Questions.** No defaults: the client writes their own. Off-topic questions are refused, with an override. One
   small request per question states how it will be read (population, years, study types, what counts as the answer,
   assumptions, ambiguities); the client confirms or edits it. Years written in a question ("the last 50 years") are
   read by code. Every agent then works within the confirmed scope, and the briefing restates it.
5. **Run.** Full coverage by default: every paper found is triaged and every relevant paper is read. An optional cap
   (Advanced) limits time and cost, with a rough estimate shown. Progress is shown stage by stage. Results: Briefing, Evidence, Library (approve library requests, upload
   PDFs or expert translations), Ask, Run report, Save.

## Safeguards kept from v4.x
Era sweep (eras from the compound's literature), reference chasing, coverage-gap filling, triage, free PDFs, library
"how to get it" for every paper with no free copy (see below), the expert-translation rule (non-English papers are not read until an expert translation
is uploaded), one paper per Reader request with quotes and dose as written, unit-aware mg/day checks, Sceptic code
checks (quote overlap at least 70%, numbers, arithmetic) plus a model review with fixed issue codes, off-target and
reagent detection, second-hand detection, v4.1 confidence rules, and the Investigator's off-topic guard.

## Papers with no free copy
The Library tab gives each one the real routes, and the client chooses and sends; the app never sends or buys
anything: (1) the DOI link to the publisher's page (access check or pay per view), (2) a "Find it at my library"
OpenURL link if the library's link-resolver base URL is set, (3) the fields interlibrary-loan and document-delivery
forms ask for (article title, authors, journal, ISSN, year, volume, issue, pages, DOI, PMID) as text or a CSV for a
bulk order, and (4) a draft e-mail to the author when an address is in the record. Status: needed → requested (the
client marks it, saying how) → received (PDF uploaded, then read and checked).

For deployment, a commercial document-delivery service plugs in at `Run.order_copy()` in
`evidence_agent/pipeline.py`: orders up to `spend_limit_per_paper` without asking, above it only with a named
person's approval, all logged with the run. It is not connected in this version.

## Secrets (App settings → Secrets)
```toml
GOOGLE_API_KEY = "..."   # required: Google AI Studio key (both modes use it)
CONTACT_EMAIL = "..."    # optional: sent to Unpaywall when looking for free full texts
LIBRARY_RESOLVER_URL = "..."   # optional: your library's OpenURL resolver base URL (can also be typed in the app)
```
`MODEL_MODE` is no longer used: the mode is chosen in the app.

The free host forgets runs when it restarts, so download `state.json` from the Save tab and load it later to carry on.
