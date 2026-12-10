"""Clicks through the Streamlit app with Streamlit's test runner, using the offline mocks (no network, no model).
Run: python tests/test_app.py"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GOOGLE_API_KEY", "test-key")
import test_offline as T                      # installs the network mocks
import evidence_agent as EA
from streamlit.testing.v1 import AppTest


class FakeLLMFactory(T.FakeLLM):
    def __init__(self, mode="dev", call_log=None, **kw):
        super().__init__()
        self.mode = mode
        if call_log is not None:
            self.calls = call_log


EA.LLM = FakeLLMFactory
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "streamlit_app.py")


def click(at, label):
    labels = [b.label for b in at.button]
    assert label in labels, (label, labels)
    at.button[labels.index(label)].click().run()


def test_app_flow():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert [b.label for b in at.button] == ["Run in Development mode", "Run in Final mode"]
    assert "evidence_agent.pipeline" in sys.modules       # (imported by this test, not by the app's first page)
    click(at, "Run in Development mode")
    at.text_input[0].input("french fries")
    click(at, "Continue")
    assert any("Out of scope" in e.value for e in at.error), [e.value for e in at.error]
    assert any("Defined substances only" in c.value for c in at.caption)          # the rule applied is shown
    click(at, "Try another name")
    at.text_input[0].input(T.DRUG)
    click(at, "Continue")
    assert any("Which names" in s.value for s in at.subheader)
    assert any(e.label.startswith("Show excluded") for e in at.expander)          # junk set aside, not deleted
    rows = at.session_state["name_rows"]
    assert next(n for n in rows if n["name"] == "Pilot 12")["cls"] == "junk"
    click(at, "Continue")
    assert any("Which languages" in s.value for s in at.subheader)
    cont = [b for b in at.button if b.label == "Continue"][0]
    assert cont.disabled                                                          # nothing ticked by default
    assert sum(1 for c in at.session_state["lang_ticks"].values() if c) == 0
    assert len([l for l in at.session_state["langs"] if l["name"] == "German"]) == 1
    click(at, "Tick all")
    click(at, "Continue")
    at.text_area[0].input("What adverse events have been reported?\nWho won the racing championship?")
    click(at, "Check my questions")
    assert any("racing" in e.value for e in at.error)
    assert any("How the agents will read" in m.value for m in at.markdown)
    assert sorted(at.multiselect[0].value) == ["animal", "human", "in vitro"]     # not limited by the question: all
    at.multiselect[0].set_value(["human"]).run()                              # the client narrows it to people
    click(at, "Confirm and continue")
    assert at.session_state["questions"][0]["scope"]["population"] == "human"
    assert "species" in at.session_state["questions"][0]["scope"]["edited"]
    assert any("Full coverage" in i.value for i in at.info)
    click(at, "Run the agents")
    for _ in range(60):                                  # the run happens in a background thread
        at.run()
        if not at.exception and any(t.label == "Briefing" for t in at.tabs):
            break
        time.sleep(1)
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs][:6] == ["Briefing", "Evidence", "Library", "Ask", "Run report", "Save"]
    assert any("never sends or buys anything" in m.value for m in at.markdown)
    marks = [b for b in at.button if b.label == "Mark as requested"]
    if marks:
        marks[0].click().run()
        assert any(o["status"].startswith("REQUESTED") for o in at.session_state["run"].state["outbox"])
    at.text_area[0].input("How do I cook french fries?")
    at.button[[b.label for b in at.button].index("Ask")].click().run()
    assert any("Out of scope" in m.value for m in at.markdown)
    click(at, "Ask anyway (override the scope guard)")
    assert not at.exception, at.exception
    # Start a new search: warns, offers the download, then goes back to the compound screen in the same mode
    at.button[[b.key for b in at.button].index("new_search_end")].click().run()
    assert any("Start a new search?" in w.value for w in at.warning)
    click(at, "Cancel")
    assert "confirm_new" not in at.session_state and "run" in at.session_state
    # from the sidebar: the question must appear in the sidebar itself (the page may be scrolled far down)
    at.sidebar.button[[b.key for b in at.sidebar.button].index("new_search_sidebar")].click().run()
    assert any("Start a new search?" in w.value for w in at.sidebar.warning), "confirmation not shown in the sidebar"
    sb = [b.label for b in at.sidebar.button]
    at.sidebar.button[sb.index("New search, keep Development mode")].click().run()
    assert "run" not in at.session_state and "compound" not in at.session_state and at.session_state["mode"] == "dev"
    assert at.text_input[0].label == "Drug or compound"
    at.text_input[0].input(T.DRUG)
    click(at, "Continue")
    assert any("Which names" in s.value for s in at.subheader)             # a fresh start, no leftovers
    click(at, "Start a new search")                                         # (sidebar) no results yet: clears at once
    assert "compound" not in at.session_state


if __name__ == "__main__":
    test_app_flow()
    print("app test passed")
