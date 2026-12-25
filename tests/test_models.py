"""Swapping models: the file that names them, and open models behind an OpenAI-style server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("pydantic")
from conftest import blank_scene  # noqa: E402

from lookout import models  # noqa: E402
from lookout.agent import commanders  # noqa: E402
from lookout.agent.commanders import ClaudeCommander, CommanderFailed, OpenModelCommander, RuleCommander  # noqa: E402
from lookout.agent.step import PROMPT  # noqa: E402
from lookout.missions import scenarios  # noqa: E402
from lookout.search.answer import form  # noqa: E402

FILE = Path(__file__).parent.parent / "models.toml"
GOOD = dict(
    thought="Look at the barn.",
    retract=[],
    ground=[],
    cleared=[],
    people=[dict(person="hiker", how_many=1, wears=["red"], status=None, source="1")],
    targets=[dict(person="hiker", place="barn", strength="likely", source="1")],
)
MESSAGE = """Time 12 s. 200 s of flight left.

NEW
Report 1, Farmer: "Someone in red is at the barn, not at the mill."

EARLIER REPORTS
0, brief: "Find them."

PEOPLE
others (2), missing. No targets.

PLACES
barn: Red roof.
mill:"""
FORM = form(["barn", "mill"], ["0", "1"])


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


def test_an_open_model_gets_the_same_prompt_and_a_form_with_only_real_names(server, monkeypatch):
    url, answers, asked = server
    monkeypatch.setenv("TEST_KEY", "abc")
    answers.append((200, f"```json\n{json.dumps(GOOD)}\n```"))
    answer = OpenModelCommander("some-model", url, key_env="TEST_KEY", reasoning_effort="none").ask(
        PROMPT, MESSAGE, FORM
    )
    assert answer.targets[0].place == "barn" and answer.people[0].wears == ["red"]
    path, headers, sent = asked[0]
    assert (
        path == "/v1/chat/completions"
        and headers["Authorization"] == "Bearer abc"
        and sent["reasoning_effort"] == "none"
    )
    schema = json.dumps(sent["response_format"]["json_schema"]["schema"])
    assert '"north of barn"' in schema and '"castle"' not in schema and '"enum": ["0", "1"]' in schema
    assert (
        sent["messages"][0]["content"] == PROMPT
        and sent["messages"][1]["content"] == MESSAGE
        and sent["temperature"] == 0
    )


def test_a_wrong_answer_gets_one_second_chance(server):
    url, answers, asked = server
    castle = {**GOOD, "targets": [{**GOOD["targets"][0], "place": "castle"}]}
    answers += [(200, json.dumps(castle)), (200, json.dumps(GOOD))]
    assert OpenModelCommander("m", url).ask(PROMPT, MESSAGE, FORM).targets[0].place == "barn"
    assert "does not fit" in asked[1][2]["messages"][-1]["content"]
    answers += [(200, "I think the barn."), (200, "Really, the barn.")]
    with pytest.raises(CommanderFailed, match="does not fit"):
        OpenModelCommander("m", url).ask(PROMPT, MESSAGE, FORM)


def test_a_server_that_fails_or_is_missing_is_a_planner_failure(server):
    url, answers, _ = server
    answers.append((500, ""))
    with pytest.raises(CommanderFailed, match="500"):
        OpenModelCommander("m", url).ask(PROMPT, MESSAGE, FORM)
    with pytest.raises(CommanderFailed, match="could not answer"):
        OpenModelCommander("m", "http://127.0.0.1:9/v1", timeout_s=1).ask(PROMPT, MESSAGE, FORM)


def test_claude_is_asked_for_the_same_form():
    class Client:
        def __init__(self):
            self.beta = self.messages = self

        def parse(self, **kwargs):
            self.sent = kwargs
            answer = kwargs["output_format"](**GOOD)
            return type("Response", (), dict(stop_reason="end_turn", parsed_output=answer, usage=None, model="m"))()

    pytest.importorskip("anthropic")
    client = Client()
    assert ClaudeCommander(client=client).ask(PROMPT, MESSAGE, FORM).targets[0].place == "barn"
    assert (
        client.sent["output_format"] is FORM
        and client.sent["system"] == PROMPT
        and client.sent["messages"][0]["content"] == MESSAGE
    )


def test_the_fixed_rules_only_match_names_word_for_word():
    answer = RuleCommander().ask(PROMPT, MESSAGE, FORM)
    assert [(t.person, t.place, t.strength, t.source) for t in answer.targets] == [
        ("others", "barn", "possible", "1"),
        ("others", "mill", "possible", "1"),
    ]
    # "not at the mill" is beyond it, and so is who the report is about
    assert answer.people == [] and answer.retract == []
    ground = form(["barn", "mill"], ["0", "1"], look_up=True)
    assert RuleCommander().ask(PROMPT, MESSAGE, ground).look_up is None


def test_every_entry_in_the_file_can_be_built():
    pytest.importorskip("anthropic")
    choices = models.read(FILE)
    scene = blank_scene()
    for entry in choices["commander"].values():
        commander = models.commander(entry)
        assert commander is None or commander.name
    assert isinstance(models.commander(choices["commander"]["rules"]), RuleCommander)
    assert (
        models.high(choices["high"]["none"]) is None
        and models.high(choices["high"]["colour"]).analyse(scene.image, 0.1).ndim == 2
    )
    assert models.low(choices["low"]["simulated"], scene).detect
    assert models.judge(choices["judge"]["none"]) is None
    sonnet = models.judge(choices["judge"]["claude-sonnet"])
    assert sonnet.floor == 0.20 and sonnet.others_in == 2 and sonnet.sight.chance(0.036) > 0.3


def test_mistakes_in_the_file_are_explained(tmp_path):
    for text, message in (
        ("[commander.a]\nlabel='x'\nprovider='rules'\n", "at least one entry"),
        (
            "[commander.a]\nlabel='x'\nprovider='magic'\n[high.a]\nlabel='x'\nprovider='none'\n"
            "[low.a]\nlabel='x'\nprovider='simulated'\n[judge.a]\nlabel='x'\nprovider='none'\n",
            "commander.a needs",
        ),
    ):
        (tmp_path / "models.toml").write_text(text)
        with pytest.raises(ValueError, match=message):
            models.read(tmp_path / "models.toml")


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
    assert (
        models.problem({**entry, "model": "here"}) is None
        and models.problem({**entry, "model": "gone"}) == "not downloaded"
    )
    assert models.problem({**entry, "model": "here", "url": "http://127.0.0.1:9/v1"}) == "server not running"
    assert models.problem(dict(provider="rfdetr", label="x", checkpoint="nowhere.pth")) == "not trained yet"
    assert models.problem(dict(provider="colour", label="x")) is None


@pytest.mark.parametrize(
    "cause, status, requests",
    [
        ("ConnectTimeout", 0, 1),
        ("ReadTimeout", 0, 1),
        ("ConnectError", 0, 2),
        ("ReadError", 0, 2),
        (None, 529, 2),
        (None, 429, 2),
        (None, 400, 1),
    ],
)
def test_claude_is_not_waited_for_twice_but_an_error_that_comes_at_once_is_tried_again(
    monkeypatch, cause, status, requests
):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    monkeypatch.setattr(commanders, "AGAIN_S", 0.0, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    sent = []

    def fail(request):
        sent.append(request)
        if cause:
            raise getattr(httpx2, cause)("", request=request)
        return httpx2.Response(status, json={"type": "error", "error": {"type": "api_error", "message": "no"}})

    commander = ClaudeCommander()
    client = commander.claude.client
    commander.claude.client = client.with_options(http_client=httpx2.Client(transport=httpx2.MockTransport(fail)))
    with pytest.raises(CommanderFailed):
        commander.ask(PROMPT, MESSAGE, FORM)
    assert len(sent) == requests and client.timeout == 45 and isinstance(client, anthropic.Anthropic)


def test_files_are_found_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert set(models.read()) == set(models.ROLES) and scenarios.available()
