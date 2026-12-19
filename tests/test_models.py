"""Swapping models: the file that names them, and open models behind an OpenAI-style server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
from conftest import blank_scene  # noqa: E402

from lookout import models  # noqa: E402
from lookout.planners import Briefing, ClaudePlanner, OpenModelPlanner, PlannerFailed, RulePlanner, decision_for  # noqa: E402

FILE = Path(__file__).parent.parent / "models.toml"
GOOD = dict(thought="Look at the barn.", action="search", side="in", place="barn", query=None, drop=[],
            clues=[dict(report=1, side="in", place="barn", effect="more likely", trust="high")])


def option(name):
    return dict(name=name, expected=0.2, searched=0.0, surveyed=False, cover={"buildings": 0.6, "water": 0.4}, photos=4,
                seconds=30.0, finds=0.1, per_minute=0.2, problem=None)


@pytest.fixture
def briefing():
    situation = dict(t=12.0, where="in barn", altitude_m=40.0, doing="searching", search_s=200.0, found=0, missing=2, sightings=[], landed=False,
                     clues=[], next_best=["barn: 0.1 people in 30 s"], options=[option("barn"), option("mill")])
    return Briefing("Find them.", [dict(name="barn", about="Red roof."), dict(name="mill", about="")], situation,
                    ["Report 1, Farmer, at 0 s: Someone is at the barn."], ["Report 1, Farmer, at 0 s: Someone is at the barn."], [])


@pytest.fixture
def server():
    """Answers with whatever is in `answers`, in order, and remembers what it was asked."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append((self.path, self.headers, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            status, text = answers.pop(0)
            body = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self._send(status, body)

        def do_GET(self):
            self._send(200, json.dumps({"data": [{"id": "here"}]}).encode())

        def _send(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    answers, asked = [], []
    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1", answers, asked
    http.shutdown()
    http.server_close()


def test_an_open_model_gets_the_same_prompt_and_only_real_place_names(server, briefing, monkeypatch):
    url, answers, asked = server
    monkeypatch.setenv("TEST_KEY", "abc")
    answers.append((200, f"```json\n{json.dumps(GOOD)}\n```"))
    decision = OpenModelPlanner("some-model", url, key_env="TEST_KEY", reasoning_effort="none").decide(briefing)
    assert decision.place == "barn" and decision.clues[0].trust == "high"
    path, headers, sent = asked[0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer abc" and sent["reasoning_effort"] == "none"
    schema = json.dumps(sent["response_format"]["json_schema"]["schema"])
    assert '["barn", "mill"]' in schema and "Someone is at the barn" in sent["messages"][1]["content"]


def test_a_wrong_answer_gets_one_second_chance(server, briefing):
    url, answers, asked = server
    answers += [(200, json.dumps({**GOOD, "place": "castle"})), (200, json.dumps(GOOD))]
    assert OpenModelPlanner("m", url).decide(briefing).place == "barn"
    assert "does not fit" in asked[1][2]["messages"][-1]["content"]
    answers += [(200, "I think the barn."), (200, "Really, the barn.")]
    with pytest.raises(PlannerFailed, match="does not fit"):
        OpenModelPlanner("m", url).decide(briefing)


def test_a_server_that_fails_or_is_missing_is_a_planner_failure(server, briefing):
    url, answers, _ = server
    answers.append((500, ""))
    with pytest.raises(PlannerFailed, match="500"):
        OpenModelPlanner("m", url).decide(briefing)
    with pytest.raises(PlannerFailed, match="could not answer"):
        OpenModelPlanner("m", "http://127.0.0.1:9/v1", timeout_s=1).decide(briefing)


def test_claude_is_asked_for_the_same_format(briefing):
    class Client:
        def __init__(self):
            self.beta = self.messages = self

        def parse(self, **kwargs):
            self.sent = kwargs
            answer = kwargs["output_format"](**GOOD)
            return type("Response", (), dict(stop_reason="end_turn", parsed_output=answer))()
    pytest.importorskip("anthropic")
    client = Client()
    assert ClaudePlanner(client=client).decide(briefing).place == "barn"
    assert client.sent["output_format"] is decision_for(("barn", "mill")) and "Find them." in client.sent["messages"][0]["content"]


def test_every_entry_in_the_file_can_be_built():
    pytest.importorskip("anthropic")
    choices = models.read(FILE)
    scene = blank_scene()
    for entry in choices["commander"].values():
        planner = models.commander(entry)
        assert planner is None or planner.name
    assert isinstance(models.commander(choices["commander"]["rules"]), RulePlanner)
    assert models.high(choices["high"]["none"]) is None and models.high(choices["high"]["colour"]).analyse(scene.image, 0.1).ndim == 2
    assert models.low(choices["low"]["simulated"], scene).detect


def test_mistakes_in_the_file_are_explained(tmp_path):
    for text, message in (("[commander.a]\nlabel='x'\nprovider='rules'\n", "at least one entry"),
                          ("[commander.a]\nlabel='x'\nprovider='magic'\n[high.a]\nlabel='x'\nprovider='none'\n"
                           "[low.a]\nlabel='x'\nprovider='simulated'\n", "commander.a needs")):
        (tmp_path / "models.toml").write_text(text)
        with pytest.raises(ValueError, match=message):
            models.read(tmp_path / "models.toml")


def test_ground_beside_a_place_is_not_itself_offered_as_a_place(briefing):
    briefing.situation["options"].append(option("north of mill"))
    schema = json.dumps(briefing.answer_type.model_json_schema())
    assert '["barn", "mill"]' in schema and "north of mill" not in schema


def test_claude_needs_a_key_or_a_sign_in(monkeypatch, tmp_path):
    pytest.importorskip("anthropic")
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    entry = dict(provider="anthropic", label="x", model="claude-opus-5-5")
    assert models.problem(entry) == "nobody is signed in"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    assert models.problem(entry) is None


def test_models_that_cannot_run_say_why(server):
    url, *_ = server
    entry = dict(provider="open", label="x", url=url)
    assert models.problem({**entry, "model": "here"}) is None and models.problem({**entry, "model": "gone"}) == "not downloaded"
    assert models.problem({**entry, "model": "here", "url": "http://127.0.0.1:9/v1"}) == "server not running"
    assert models.problem(dict(provider="rfdetr", label="x", checkpoint="nowhere.pth")) == "not trained yet"
    assert models.problem(dict(provider="colour", label="x")) is None
