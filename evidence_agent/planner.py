"""The Planner: the first agent, before any searching. It owns everything that shapes a run, for any compound and
any question, and hands the client each decision to confirm:

  1. scope guard     is this a single defined compound? (PubChem structure or ChEMBL molecule; no model judgement)
  2. names           every registry name, cleaned in three layers (code, one sorting request, grouped for the client)
  3. languages       which languages the compound's literature is written in (Europe PMC counts)
  4. question scope  for each question: on-topic check, then how it will be read (population, years, study types,
                     what counts as the answer and its units, assumptions, ambiguities), for the client to confirm

What the client confirms is saved with the run, and every later agent works from it: nothing downstream is written
for one population, one kind of question or one compound."""
from .names import gather_names, classify_names
from .literature import detect_languages
from .scope import check_compound, check_questions, interpret_questions, apply_scope, scope_text, ALLOWED_SPECIES


class Planner:
    agent = "Planner"

    def __init__(self, llm, compound):
        self.llm, self.compound = llm, " ".join(str(compound).split())
        self.found = self.scope = None

    def check_compound(self):
        """Step 1. Registry lookups in parallel, then the scope guard. Returns the scope dict (refusal or None)."""
        self.found = gather_names(self.compound)
        self.scope = check_compound(self.llm, self.compound, self.found.get("structure"), self.found["chembl"])
        return self.scope

    def names(self):
        """Step 2. The registry names, sorted into classes, with default ticks (see names.CLASSES)."""
        if self.found is None:
            self.check_compound()
        return classify_names(self.llm, self.compound, self.found["names"])

    @staticmethod
    def languages(chosen_names):
        """Step 3. Languages of the literature for the chosen names, alphabetical, nothing ticked."""
        return detect_languages(chosen_names)

    def questions(self, chosen_names, texts):
        """Step 4. On-topic check (one request), then each question's proposed scope (one small request each, in
        parallel). Each question dict carries "scope" (to show and edit) and "window"."""
        qs = check_questions(self.llm, self.compound, chosen_names, texts)
        return interpret_questions(self.llm, self.compound, qs)

    @staticmethod
    def confirm(question, **edits):
        """Store the client's edits to a question's scope: species (a list of "human", "animal", "in vitro") or
        population, from_year, to_year, study_types, outcome. The proposal stays in scope["proposed_population"]."""
        if "population" in edits and "species" not in edits:
            edits["species"] = sorted(ALLOWED_SPECIES.get(edits["population"], ALLOWED_SPECIES["any"]))
        changed = sorted(k for k, v in edits.items() if (question.get("scope") or {}).get(k) != v)
        return apply_scope(question, dict(question.get("scope") or {}, **edits, edited=changed, confirmed_by_client=True))

    describe = staticmethod(scope_text)
