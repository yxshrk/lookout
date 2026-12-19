"""The agent's judgement, kept apart from its tools.

A planner is asked for one decision at a time. It reads the brief, the field
reports, what the high-altitude model saw and what each place is worth, and
says three things: what the reports mean for which places, which reports no
longer count, and whether the drone should go somewhere at once. It names
places and never gives coordinates, and it never sees a photo.

What a place is worth per minute of battery is worked out in code (choose.py),
so the language model does what it is good at, reading, and not arithmetic.
Any model can sit here: Claude, or an open model behind an OpenAI-style server.
RulePlanner uses no language model at all. It is what the others have to beat.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from .choose import side_of
from .intel import words

CLAUDE = "claude-opus-5-5"
Side = Literal["in", "north of", "east of", "south of", "west of"]


def spot(side: str, place: str) -> str:
    """The name the drone knows the ground by."""
    return place if side == "in" else f"{side} {place}"


class ClueNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report: int = Field(description="number of the report this comes from; 0 for the brief")
    side: Side = Field(description="in the place itself, or on the ground right beside it")
    place: str
    effect: Literal["more likely", "less likely"]
    trust: Literal["low", "medium", "high"] = Field(description="how far to believe it")


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thought: str = Field(description="for each new report, in a few words: which place on the list it points to, and "
                         "whether to believe it. Then what follows")
    clues: list[ClueNote] = Field(description="what the new reports say about places; often empty")
    drop: list[int] = Field(description="numbers of earlier reports that no longer count; usually empty")
    action: Literal["search", "survey", "carry_on", "look_up", "go_home"]
    side: Side = Field(description="for search and survey: in the place, or right beside it")
    place: str | None = Field(description="for search and survey: where")
    query: str | None = Field(description="for look_up: what to search the team's notes for")


def carry_on(thought: str) -> Decision:
    return Decision(thought=thought, clues=[], drop=[], action="carry_on", side="in", place=None, query=None)


@lru_cache(maxsize=64)
def decision_for(places: tuple[str, ...]) -> type[Decision]:
    """The answer format with only real place names allowed, so a model cannot invent one."""
    if not places:
        return Decision
    name = Literal[places]
    note = create_model("ClueNote", __base__=ClueNote, place=(name, ...))
    return create_model("Decision", __base__=Decision,
                        clues=(list[note], Decision.model_fields["clues"]),
                        place=(name | None, Decision.model_fields["place"]))


@dataclass
class Briefing:
    """Everything a planner may base its next decision on. `situation` is what the drone's tool returned."""

    brief: str
    places: list[dict]
    situation: dict
    reports: list[str]  # every report so far, oldest first
    new_reports: list[str]
    events: list[str]  # what the drone did since the last decision
    history: list[str] = field(default_factory=list)  # earlier decisions and what came of them
    notes: list[str] = field(default_factory=list)  # what was looked up for this decision
    may_look_up: bool = True

    @property
    def answer_type(self) -> type[Decision]:
        return decision_for(tuple(o["name"] for o in self.situation["options"] if not side_of(o["name"])))


class Planner(Protocol):
    name: str

    def decide(self, briefing: Briefing) -> Decision: ...


class PlannerFailed(RuntimeError):
    """The model gave no usable answer. The drone carries on by itself."""


CANCEL = frozenset(words("ignore disregard wrong mistaken mistake sorry cancel false volunteers"))


class RulePlanner:
    """Takes every place a report names as likely and goes there, or as unlikely if the report contains a word
    like "ignore". It cannot tell who is right, how old a sighting is, or what a description refers to."""

    name = "fixed rules"

    def decide(self, briefing: Briefing) -> Decision:
        texts = [(int(re.match(r"Report (\d+)", r)[1]), r.split(": ", 1)[-1]) for r in briefing.new_reports]
        if not briefing.history:
            texts.insert(0, (0, briefing.brief))
        clues, go = [], None
        for number, text in texts:
            said = set(words(text))
            for place in briefing.places:
                if set(words(place["name"])) <= said:
                    likely = not said & CANCEL
                    clues.append(ClueNote(report=number, side="in", place=place["name"], trust="medium",
                                          effect="more likely" if likely else "less likely"))
                    go = place["name"] if likely else go
        if go:
            return Decision(thought=f"A report names the {go}, so look there.", clues=clues, drop=[], action="search",
                            side="in", place=go, query=None)
        return Decision(thought="A report cancels an earlier one." if clues else "No place named, so let the drone carry on.",
                        clues=clues, drop=[], action="carry_on", side="in", place=None, query=None)


DECIDE_PROMPT = """You are the mission commander for one search-and-rescue drone. People are missing, there is far more \
ground than one battery covers, and reports keep arriving. Some are vague, old or wrong.

How the drone works, without your help:
- It flies itself, avoids no-fly zones and always keeps enough battery to get home.
- High up, its high-altitude model reads one wide photo and says what covers the ground: water, buildings, trees or dry ground.
- Low down, its person detector looks for people and goes closer when unsure.
- A map holds how many people to expect in each place. With no order from you, the drone goes wherever code works out it will find the most people per minute of battery. The arithmetic is done: do not redo it.

So your job is what code cannot do: understand what people say, and judge what to believe. Each time something changes you give one answer.

clues: what the new reports tell about places on the list.
- One clue for each place a report makes more or less likely. Work out which place people mean from its description.
- side is "in", unless the report itself puts them beside a place. Someone who sees the school just south of them is north of the school: side "north of", place "school".
- Check who a report is about. Other people being safe says nothing about the ones still missing.
- trust high: a reliable source saw a missing person there, recently. medium: a good reason to look, such as a partial or second-hand sighting, or where such a person would go. low: a guess.
- "less likely" when a reliable source says nobody is there.
- The brief is report 0. Every place it mentions needs a clue before take-off.
- Do not repeat clues that are already on the map.

drop: numbers of earlier reports that no longer count.
- A report that turned out to be wrong or was taken back: drop it, or the drone will still go there.
- Only a sighting marked confirmed is a find. Wide photos show what covers the ground, never people.
- A find settles the clues about its place by itself, so leave those. If that report was about more people than were found, add its clue again.
- A report that says someone is safe is a reason to drop the earlier one about them, not itself.

action:
- carry_on: let the drone go wherever is worth most. Right most of the time: your clues already change that.
- search: go down and look for people in one place now. For when waiting is wrong, such as someone in immediate danger, or when you know better than the numbers.
- survey: fly high over one place first and see what covers it. For when you cannot tell whether going down is worth it.
- look_up: search the team's notes (how lost people behave, floods, judging reports). You then decide again. The drone keeps flying, so only when it could change your answer.
- go_home: end the search early. Almost never right.

Combine what you have: a report says where, the ground cover says whether a person could be there, the numbers say what it costs. Someone waiting for rescue from a flood is on a roof, in a tree or on dry ground, not in open water. There can be more missing people than the reports mention. If a place has been searched well and nobody was there, move on.

Be brief. Every second you take is a second flown."""

SHOWN_DECISIONS = 6


def describe(b: Briefing) -> str:
    """The briefing in words and numbers, as the model reads it."""
    s = b.situation
    about = {p["name"]: p["about"] for p in b.places}
    lines = ["Places on the team's map:"]
    for o in s["options"]:
        cover = ", ".join(f"{share:.0%} {what}" for what, share in sorted(o["cover"].items(), key=lambda kv: -kv[1]))
        lines.append(f"- {o['name']}: " + (f"{about[o['name']]} " if about.get(o["name"]) else "")
                     + (f"{'Wide photo' if o['surveyed'] else 'Satellite'}: {cover}. " if cover else "")
                     + f"{o['expected']:.2f} people expected, {o['searched']:.0%} searched, "
                     + (f"cannot be searched: {o['problem']}." if o["problem"] else f"{o['seconds']:.0f} s to go and search."))
    lines += [
        f"\nNow, {s['t']:.0f} s into the flight: {s['search_s']:.0f} s left for searching. The drone is {s['where'] or 'in the air'}, "
        f"{s['altitude_m']:.0f} m up, {s['doing']}.",
        "\nBy itself it would go next to:",
        *([f"- {line}" for line in s["next_best"]] or ["- nowhere: home"]),
        f"\nFound so far: {s['found']}. Still missing: {s['missing'] or 'nobody we know of'}. Sightings:",
        *([f"- {v['status']}, {v['score']:.0%} sure: {v['about']}" for v in s["sightings"]] or ["- none yet"]),
        "\nClues on the map:",
        *([f"- report {c['report']}: {c['place']} {'more' if c['likely'] else 'less'} likely, {c['trust']} trust"
             + (" (settled: someone was found there)" if c["settled"] else "")
           for c in s["clues"]] or ["- none"]),
        "\nYour last decisions:",
        *(b.history[-SHOWN_DECISIONS:] or ["None. This is the plan before take-off."]),
    ]
    earlier = [r for r in b.reports if r not in b.new_reports]
    brief = f"<report>Report 0, the brief: {b.brief}</report>"
    lines += ["\nEarlier reports:", brief, *(f"<report>{r}</report>" for r in earlier)] if b.history else []
    lines += ["\nNew:", *([] if b.history else [brief]), *(f"<report>{r}</report>" for r in b.new_reports), *(f"- {e}" for e in b.events)]
    if not b.new_reports and not b.events:
        lines.append("- nothing has happened; the drone has been searching")
    if b.notes:
        lines += ["\nWhat you looked up:", *b.notes]
    lines.append("\nWhat next?" + ("" if b.may_look_up else " You have looked up enough: decide now, without look_up."))
    return "\n".join(lines)


class ClaudePlanner:
    """Reads the reports with Claude. Needs `ant auth login` or ANTHROPIC_API_KEY."""

    def __init__(self, model: str = CLAUDE, effort: str = "low", client=None, name: str = "Claude") -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=45.0, max_retries=1)  # a late answer is worth little to a flying drone
        self.client, self.model, self.effort, self.name = client, model, effort, name

    def decide(self, briefing: Briefing) -> Decision:
        import anthropic

        try:
            response = self.client.beta.messages.parse(
                model=self.model, max_tokens=8000, system=DECIDE_PROMPT,
                messages=[{"role": "user", "content": describe(briefing)}],
                output_format=briefing.answer_type, output_config={"effort": self.effort},
                # if a safety filter declines, the API retries on another Claude model instead of failing
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except anthropic.AuthenticationError as error:
            raise PlannerFailed("Claude did not accept the sign-in") from error
        except TypeError as error:  # what the SDK raises when it finds no sign-in at all
            if "authentication" not in str(error):
                raise
            raise PlannerFailed("Nobody is signed in to Claude on this computer") from error
        except anthropic.AnthropicError as error:
            raise PlannerFailed(f"Claude could not answer ({type(error).__name__})") from error
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise PlannerFailed(f"Claude stopped without an answer ({response.stop_reason})")
        return response.parsed_output


class OpenModelPlanner:
    """Any open model behind a server that speaks the OpenAI chat format: vLLM, Ollama, LM Studio, llama.cpp.

    The prompt, the answer format and the rest of the system are exactly the ones Claude gets."""

    def __init__(self, model: str, url: str, name: str | None = None, key_env: str | None = None,
                 timeout_s: float = 60.0, max_tokens: int = 1500, **extra) -> None:
        """`extra` is added to every request, for settings only some servers have."""
        self.model, self.url, self.name = model, url.rstrip("/"), name or model
        self.key_env, self.timeout_s, self.max_tokens, self.extra = key_env, timeout_s, max_tokens, extra

    def decide(self, briefing: Briefing) -> Decision:
        answer_type = briefing.answer_type
        messages = [{"role": "system", "content": DECIDE_PROMPT}, {"role": "user", "content": describe(briefing)}]
        for _ in range(2):  # one chance to correct an answer that does not fit the format
            text = self._ask(messages, answer_type.model_json_schema())
            try:
                return answer_type.model_validate_json(text[text.find("{"):text.rfind("}") + 1])
            except ValidationError as error:
                wrong = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}" for e in error.errors()[:3])
            messages += [{"role": "assistant", "content": text}, {"role": "user", "content": f"That does not fit: {wrong}. Answer again."}]
        raise PlannerFailed(f"{self.name} gave an answer that does not fit the format")

    def _ask(self, messages: list[dict], schema: dict) -> str:
        data = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens,
                "response_format": {"type": "json_schema", "json_schema": {"name": "decision", "strict": True, "schema": schema}},
                **self.extra}
        headers = {"Content-Type": "application/json"}
        if self.key_env and os.environ.get(self.key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.key_env]}"
        request = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(data).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.load(response)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            raise PlannerFailed(f"{self.name} refused the request ({error.code})") from error
        except (OSError, ValueError, KeyError, IndexError) as error:
            raise PlannerFailed(f"{self.name} could not answer ({type(error).__name__})") from error
