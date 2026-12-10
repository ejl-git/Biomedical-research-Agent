"""Evidence agent: a team of agents that reviews the published evidence on any drug or compound.

Used by the Streamlit app (streamlit_app.py, the product) and the developer notebook. The Planner agent runs first
(scope guard, names, languages, question scope); the Run's agents then work within what the client confirmed.
    planner = Planner(LLM("dev"), compound); planner.check_compound(); planner.names(); ...
Step by step, the same thing:
    from evidence_agent import LLM, gather_names, check_compound, detect_languages, check_questions, Run
    llm = LLM("dev")
    found = gather_names(compound)                        # every known name, cleaned (seconds)
    classify_names(llm, compound, found["names"])         # one request: generic, trade, chemical, junk...
    scope = check_compound(llm, compound, found["structure"], found["chembl"])
    langs = detect_languages(chosen_names)                # alphabetical, with record counts
    qs = check_questions(llm, compound, chosen_names, my_questions)
    interpret_questions(llm, compound, qs)               # stated assumptions per question; edit q["scope"], apply_scope
    run = Run(compound, chosen_names, chosen_langs, qs, "dev", scope, llm=llm)
    run.run_all(on_progress=print)
    run.ask("...")
"""
from .llm import LLM, MODEL_SETS, MODE_LABELS
from .names import gather_names, clean_synonym, classify_names, CLASSES
from .sources import MAX_SEARCH_NAMES
from .literature import detect_languages, literature_eras, lang_name, lang_key
from .scope import (COMPOUND_RULE, check_compound, check_questions, interpret_questions, interpret_question, apply_scope,
                    scope_text, POPULATIONS, SPECIES)
from .pipeline import Run, STAGES, STAGE_LABELS, DEFAULTS, ROUTES, run_name, estimate
from .text import time_window
from .planner import Planner
from .render import briefing_html, answer_html, citation, reading_level

__all__ = ["Planner", "LLM", "MODEL_SETS", "MODE_LABELS", "gather_names", "clean_synonym", "classify_names", "CLASSES",
           "lang_key", "estimate", "time_window", "interpret_questions", "interpret_question", "apply_scope", "scope_text",
           "MAX_SEARCH_NAMES", "POPULATIONS", "SPECIES", "detect_languages", "literature_eras",
           "lang_name", "COMPOUND_RULE", "check_compound", "check_questions", "Run", "ROUTES", "STAGES", "STAGE_LABELS", "DEFAULTS", "run_name",
           "briefing_html", "answer_html", "citation", "reading_level"]
