"""Evidence agent: a team of agents that reviews the published evidence on any drug or compound.

Used by the Streamlit app (streamlit_app.py, the product) and the developer notebook. Typical flow:
    from evidence_agent import LLM, gather_names, check_compound, detect_languages, check_questions, Run
    llm = LLM("dev")
    found = gather_names(compound)                        # every known name, cleaned (seconds)
    scope = check_compound(llm, compound, found["pubchem_found"], found["chembl"])
    langs = detect_languages(chosen_names)                # alphabetical, with record counts
    qs = check_questions(llm, compound, chosen_names, my_questions)
    run = Run(compound, chosen_names, chosen_langs, qs, "dev", scope, llm=llm)
    run.run_all(on_progress=print)
    run.ask("...")
"""
from .llm import LLM, MODEL_SETS, MODE_LABELS
from .names import gather_names, clean_synonym
from .literature import detect_languages, literature_eras, lang_name
from .scope import check_compound, check_questions
from .pipeline import Run, STAGES, STAGE_LABELS, DEFAULTS, run_name
from .render import briefing_html, answer_html, citation, reading_level

__all__ = ["LLM", "MODEL_SETS", "MODE_LABELS", "gather_names", "clean_synonym", "detect_languages", "literature_eras",
           "lang_name", "check_compound", "check_questions", "Run", "STAGES", "STAGE_LABELS", "DEFAULTS", "run_name",
           "briefing_html", "answer_html", "citation", "reading_level"]
