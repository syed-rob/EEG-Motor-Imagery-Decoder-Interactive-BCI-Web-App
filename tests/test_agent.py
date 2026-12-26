"""Checks the accuracy audit and the agent loop.

The agent is tested with a scripted stand-in for the AI model, so these tests
are free, offline and always give the same answer. They check our side of the
loop: tools run, errors go back to the model, and wrong reports are refused.
"""
import json
from types import SimpleNamespace as NS

import pytest

from eeg_bci import agent, audit, history

TARGETS = [(7, "imagined")]


# ------------------------------------------------------------------ audit ----

def test_readme_and_csv_cover_the_same_results_and_agree():
    in_csv, in_readme = audit.read_csv_claims(), audit.read_readme_claims()
    assert len(in_csv) == 20 and in_csv.keys() == in_readme.keys()
    for key, claim in in_readme.items():
        assert claim["cv_mean"] == pytest.approx(in_csv[key]["cv_mean"], abs=0.00051)


def test_published_number_matches_the_recordings():
    r = audit.recompute_accuracy(7, "imagined")
    assert r["matches"], r["problems"]
    assert r["measured"]["n"] == 45


def test_wrong_published_numbers_are_caught():
    claims, readme = audit.read_csv_claims(), audit.read_readme_claims()
    claims[7, "imagined"]["cv_mean"] = 0.99
    readme[7, "imagined"]["run_out"] = 0.95
    r = audit.recompute_accuracy(7, "imagined", claims, readme)
    assert not r["matches"]
    assert len(r["problems"]) == 2


def test_missing_claims_are_a_mismatch():
    r = audit.recompute_accuracy(7, "imagined", {}, {})
    assert not r["matches"] and len(r["problems"]) == 2


def test_shuffled_labels_score_near_chance():
    r = audit.shuffle_control(7, "imagined", n_shuffles=10)
    assert r["passes"] and 0.35 < r["mean_accuracy"] < 0.6


def test_database_check_notices_a_changed_label(tmp_path):
    path = tmp_path / "test.db"
    with history.connect(path) as conn:
        history.fill_baseline(conn, [7])
    assert audit.check_database(7, "imagined", path)["matches"]
    with history.connect(path) as conn:
        conn.execute("""UPDATE trials SET true_hand = CASE true_hand WHEN 'left' THEN 'right'
                                                      ELSE 'left' END
                        WHERE run = 4 AND trial_no = 1""")
    r = audit.check_database(7, "imagined", path)
    assert not r["matches"] and not r["labels_match_recordings"]


def test_database_check_on_an_empty_database(tmp_path):
    r = audit.check_database(7, "imagined", tmp_path / "empty.db")
    assert not r["matches"] and r["sql_accuracy"] is None


# ------------------------------------------------------------- agent loop ----

def call(name, **inputs):
    return NS(type="tool_use", id=f"id_{name}", name=name, input=inputs)


def report(verdict, subject=7, task="imagined"):
    return call("submit_report", summary="Done.", findings=[
        {"subject": subject, "task": task, "verdict": verdict, "explanation": "..."}])


class ScriptedModel:
    """Plays back fixed replies and records what it was sent."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []
        self.messages = self

    def create(self, **request):
        self.seen.append(list(request["messages"]))
        turn = self.turns.pop(0)
        stop, content = turn if isinstance(turn, tuple) else ("tool_use", turn)
        return NS(stop_reason=stop, content=content,
                  usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                           cache_creation_input_tokens=None))

    def last_results(self):
        return [json.loads(r["content"]) for r in self.seen[-1][-1]["content"]]


def run(model, matches=True, **kwargs):
    checks = {"recompute_accuracy": lambda s, t: {"matches": matches},
              "inspect_recordings": lambda s, t: 1 / 0}
    return agent.run_agent(model, TARGETS, checks=checks, log=lambda *_: None, **kwargs)


RECOMPUTE = call("recompute_accuracy", subject=7, task="imagined")


def test_agent_runs_tools_and_returns_the_report():
    model = ScriptedModel([RECOMPUTE], [report("confirmed")])
    result = run(model)
    assert result["report"]["findings"][0]["verdict"] == "confirmed"
    assert result["checks"] == [{"tool": "recompute_accuracy", "matches": True}]
    assert (result["tool_calls"], result["input_tokens"], result["output_tokens"]) == (2, 20, 10)
    assert model.last_results() == [{"matches": True}]


@pytest.mark.parametrize("matches, wrong, right", [
    (False, "confirmed", "mismatch"), (True, "mismatch", "confirmed")])
def test_verdict_that_contradicts_the_measurement_is_refused(matches, wrong, right):
    model = ScriptedModel([RECOMPUTE], [report(wrong)], [report(right)])
    result = run(model, matches=matches)
    assert result["report"]["findings"][0]["verdict"] == right
    assert "refused" in model.last_results()[0]


def test_report_without_measuring_is_refused():
    model = ScriptedModel([report("confirmed")], [RECOMPUTE], [report("confirmed")])
    run(model)
    assert "never run" in json.loads(model.seen[1][-1]["content"][0]["content"])["refused"][0]


def test_report_about_the_wrong_subject_is_refused():
    model = ScriptedModel([RECOMPUTE], [report("confirmed", subject=3)], [report("confirmed")])
    run(model)
    assert len(model.last_results()[0]["refused"]) == 2   # S007 missing, S003 not asked for


def test_tool_error_goes_back_to_the_model():
    broken = call("inspect_recordings", subject=7, task="imagined")
    model = ScriptedModel([broken, RECOMPUTE], [report("confirmed")])
    run(model)
    first, second = model.seen[1][-1]["content"]
    assert first["is_error"] and "ZeroDivisionError" in first["content"]
    assert not second["is_error"]


def test_agent_is_asked_for_a_report_if_it_just_stops():
    model = ScriptedModel(("end_turn", []), [RECOMPUTE], [report("confirmed")])
    run(model)
    assert "submit_report" in model.seen[1][-1]["content"]


def test_agent_gives_up_after_max_turns():
    with pytest.raises(agent.AgentError, match="2 turns"):
        run(ScriptedModel([RECOMPUTE], [RECOMPUTE]), max_turns=2)


def test_cut_off_reply_runs_no_tools():
    with pytest.raises(agent.AgentError, match="max_tokens"):
        run(ScriptedModel(("max_tokens", [RECOMPUTE])))
