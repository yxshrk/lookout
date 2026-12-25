"""The numbers in the README come from records in experiments/. Each scoring step must still print what is kept
there."""

import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCORES = (
    "benchmark/score",
    "benchmark/score_fifty",
    "benchmark/lost",
    "residents/detectors",
    "residents/second_look",
    "judge/key",
    "judge/spots",
    "drawn/measure",
    "drawn/pairs",
    "reading/check",
    "coverage/score",
    "intel/score",
)


@pytest.mark.parametrize("name", SCORES)
def test_the_kept_result_comes_from_the_kept_record(name, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(ROOT)
    kept = ROOT / "experiments" / f"{name}.txt"
    monkeypatch.setattr(
        Path, "write_text", lambda self, text, *a, **k: pytest.fail(f"{self} written") if self != kept else None
    )
    importlib.import_module(f"experiments.{name.replace('/', '.')}").score()
    assert capsys.readouterr().out == kept.read_text()


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(ROOT)
    return lambda name: importlib.import_module(f"experiments.benchmark.{name}")


LANDED = {"kind": "landed"}


@pytest.mark.parametrize(
    "events, again",
    [
        ([LANDED], False),
        (
            [{"kind": "no_answer", "why": "Claude could not answer (APITimeoutError)"}, LANDED],
            False,
        ),  # too late counts,
        (
            [{"kind": "no_answer", "why": "Qwen could not answer (TimeoutError)"}, LANDED],
            False,
        ),  # whichever model it is
        ([{"kind": "no_answer", "why": "Claude could not answer (APIConnectionError)"}, LANDED], True),
        ([{"kind": "judged", "failed": "Claude could not answer (APIConnectionError)"}, LANDED], True),
        ([{"kind": "no_answer", "why": "No connection to Claude (ConnectTimeout)"}, LANDED], True),
        ([{"kind": "crashed", "why": "RuntimeError: out of memory"}], True),
        ([{"kind": "photo"}], True),  # it never landed
    ],
)
def test_only_a_crash_or_a_lost_connection_is_flown_again(benchmark, tmp_path, events, again):
    (tmp_path / "events.json").write_text(json.dumps([*events, {"kind": "debrief"}]))
    assert bool(benchmark("run").broken(tmp_path / "events.json")) == again


@pytest.mark.parametrize(
    "cause, again",
    [
        ("ConnectTimeout", True),
        ("ConnectError", True),
        ("WriteTimeout", True),
        ("ReadError", True),
        ("ReadTimeout", False),
    ],
)
def test_a_connection_that_does_not_open_is_not_held_against_claude_but_a_slow_answer_is(
    benchmark, tmp_path, cause, again
):
    anthropic = pytest.importorskip("anthropic")
    import httpx2
    from PIL import Image

    from lookout.agent.commanders import ClaudeCommander, CommanderFailed
    from lookout.search.answer import Answer
    from lookout.vision.judge import ClaudeJudge, JudgeFailed

    def fail(request):
        raise getattr(httpx2, cause)("", request=request)

    client = anthropic.Anthropic(
        api_key="test", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(fail))
    )
    with pytest.raises(CommanderFailed) as asked:
        ClaudeCommander(client=client).ask("", "", Answer)
    with pytest.raises(JudgeFailed) as judged:
        ClaudeJudge(client=client).judge(Image.new("RGB", (8, 8)), 1)
    for event in ({"kind": "no_answer", "why": str(asked.value)}, {"kind": "judged", "failed": str(judged.value)}):
        (tmp_path / "events.json").write_text(json.dumps([event, LANDED]))
        assert bool(benchmark("run").broken(tmp_path / "events.json")) == again


def test_a_place_called_empty_twice_counts_once_and_one_that_was_refused_not_at_all(benchmark):
    mission = {"reports": [{"key": {"cleared": ["barn"]}}, {"key": {}}]}
    step = {"retract": [], "cleared": [{"place": "barn", "source": "1"}, {"place": "hall", "source": "2"}]}
    refused = {
        "retract": [],
        "cleared": [{"place": "mill", "source": "2"}],
        "refused": ["'mill' not cleared: report 2 has been taken back."],
    }
    lines = benchmark("record").against_key([step, step, refused], mission)["cleared"]
    assert {tuple(line) for line in lines} == {("barn", "1", True), ("hall", "2", False)}
    flights = [json.loads(line) for line in (ROOT / "experiments/benchmark/flights.jsonl").read_text().splitlines()]
    for f in flights:
        f["cleared"] = lines if (f["arm"], f["mission"]) == ("sonnet", "heldout-7001") else []
    table = benchmark("score").report(flights).split("a place called empty", 1)[1]
    assert next(line for line in table.splitlines() if line.startswith("sonnet")).split()[1:4] == ["1", "of", "2"]


def test_steps_the_keyword_rules_took_for_a_model_that_was_away_are_not_counted_as_its_own(benchmark):
    kinds = ["decision", "handed_over", "decision", "decision", "handed_back", "decision", "handed_over", "decision"]
    assert [
        e["n"] for e in benchmark("record").by_the_model([{"kind": kind, "n": n} for n, kind in enumerate(kinds)])
    ] == [0, 5]


def test_a_flight_that_reported_nobody_can_be_scored(benchmark):
    near = benchmark("score").near
    assert not near({"nearest_m": None}) and not near({"nearest_m": 5.1}) and near({"nearest_m": 5.0})


def test_every_flight_says_where_its_events_are_and_the_replay_page_uses_that(benchmark):
    flights = [json.loads(line) for line in (ROOT / "experiments/benchmark/flights.jsonl").read_text().splitlines()]
    flown = {Path(f["folder"]): f["mission"] for f in flights}
    assert len(flown) == len(flights)
    assert all(flown[r.events] == r.mission for r in benchmark("replay").RECORDINGS)
