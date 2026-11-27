"""The measured baselines read answers the way they are asked: a reply's option code and p, and Jev's options and "none"."""
from matchev.external import Jev, _option_code


def test_claude_replies_map_to_options_none_or_unreadable():
    assert _option_code("C 0.85", 5) == (2, 0.85)
    assert _option_code("F 0.9", 5) == (None, 0.9)            # the code after the last option is "none"
    assert _option_code("Let me check.\nB 1", 3) == (1, 1.0)   # the last line is the answer
    assert _option_code("no idea", 5)[0] == "bad" and _option_code("Z 0.5", 5)[0] == "bad"


def test_jev_gets_every_option_plus_none_as_criteria():
    q = {"options": [["x", "opt A"], ["y", "opt B"]], "header": "Task", "record": "{}", "to": "catalogue"}
    criteria = Jev(key="k").request(q)["questions"]["pick"]["criteria"]
    assert criteria == {"A": "opt A", "B": "opt B", "C": "None of the above: no option is right."}
