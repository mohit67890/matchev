"""Reasoning-tier pilot: questions carry checkable truth, the repair loop sends checker errors back, scoring is exact."""
import json
from contextlib import nullcontext
from types import SimpleNamespace

from matchev import reason
from matchev.generate import generate


class FakeClient:
    """Answers each prompt from a script of replies; records what it was sent."""

    def __init__(self, replies):
        self.replies, self.sent, self.messages = list(replies), [], self

    def stream(self, **kw):
        self.sent.append(list(kw["messages"]))
        final = SimpleNamespace(content=[SimpleNamespace(type="text", text=self.replies.pop(0))], stop_reason="end_turn",
                                usage=SimpleNamespace(input_tokens=100, output_tokens=10))
        return nullcontext(SimpleNamespace(get_final_message=lambda: final))


def test_truth_passes_the_checker_and_a_wrong_answer_is_repaired():
    case = generate("settlement", 1, 0, "test", varied=True)[0]
    qs = [q for q in reason.questions(case) if q["truth"]["adjustments"] and set(q["truth"]["to"]) <= {r["id"] for r in q["invoices"]}]
    q = qs[0]
    right = json.dumps({**q["truth"], "p": 0.9})
    wrong = json.dumps({"to": q["truth"]["to"], "adjustments": [], "open": {}, "p": 0.9})   # leaves the gap unexplained
    client = FakeClient([wrong, right])
    r = reason.ask(client, "claude-haiku-5-5", q)
    assert r["rounds"] == 2 and not r["errors"] and r["answer"]["to"] == q["truth"]["to"]
    assert "checker rejected" in client.sent[1][-1]["content"]          # the errors went back to the model
    m = reason.score([q, q], [r, {"answer": json.loads(wrong)}])
    assert m["accuracy"] == 1.0 and m["explanation_accuracy"] == 0.5
