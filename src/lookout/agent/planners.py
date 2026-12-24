"""The models that can be the agent, kept apart from its loop.

A reader is asked one question at a time: instructions, a message, and the
form the answer has to fit. It never sees a photo and it cannot fly the drone.
Any model can sit here: Claude, or an open model behind an OpenAI-style
server. RuleReader uses no language model at all. It is what the others have
to beat.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Protocol

from pydantic import BaseModel, ValidationError

from .intel import words

CLAUDE = "claude-opus-5-5"
QUICK_S, AGAIN_S = 5.0, 1.0  # an error that Claude's side or the line gives this soon is tried once more, this much later


class Planner(Protocol):
    name: str

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        """One question, answered in the given form. Raises PlannerFailed if no usable answer comes."""


class PlannerFailed(RuntimeError):
    """The model gave no usable answer. The drone carries on with the targets it has."""


class RuleReader:
    """Makes every place a new report names word for word a possible target, for nobody in particular. It cannot
    tell who a report is about, what a description refers to, who is right, or when a report takes another back."""

    name = "fixed rules"

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        new, _, rest = message.partition("\nEARLIER REPORTS\n" if "\nEARLIER REPORTS\n" in message else "\nPEOPLE\n")
        places = [line.split(":", 1)[0] for line in message.rsplit("\nPLACES\n", 1)[-1].splitlines() if ":" in line]
        targets = []
        for number, text in re.findall(r'^Report (\d+), [^\n]*?: "(.*)"$', new, re.MULTILINE):
            said = set(words(text))
            targets += [{"person": "others", "place": place, "strength": "possible", "source": number}
                        for place in places if set(words(place)) <= said]
        named = ", ".join(t["place"] for t in targets)
        return answer_type.model_validate({"thought": f"A report names {named}." if named else "No place is named.", "retract": [],
                                           "people": [], "targets": targets, "ground": [], "cleared": [],
                                           **({"look_up": None} if "look_up" in answer_type.model_fields else {})})


def claude_failed(error: Exception) -> str:
    """What went wrong with a call to Claude, in words. The client raises the same error for a connection that never
    opened as for an answer that took too long, and only its cause tells the line's fault from the model's. A line that
    goes dead while the answer is awaited looks like a slow model from here, and counts as one."""
    import anthropic

    cause = type(error.__cause__).__name__ if error.__cause__ else type(error).__name__
    slow = isinstance(error, anthropic.APITimeoutError) and cause not in ("ConnectTimeout", "WriteTimeout", "PoolTimeout")
    if isinstance(error, anthropic.APIConnectionError) and not slow:
        return f"No connection to Claude ({cause})"
    return f"Claude could not answer ({type(error).__name__})"


class ClaudePlanner:
    """Reads the reports with Claude. Needs `ant auth login` or ANTHROPIC_API_KEY."""

    def __init__(self, model: str = CLAUDE, effort: str = "low", client=None, name: str = "Claude") -> None:
        if client is None:
            import anthropic

            # a late answer is worth little to a flying drone, so nobody waits for one twice: the client's own retry would
            client = anthropic.Anthropic(timeout=45.0, max_retries=0)
        self.client, self.model, self.effort, self.name = client, model, effort, name
        self.answered_by: list[str] = []  # the model that really answered each call: a fallback can be another one

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]):
        """One question, answered in the given form."""
        import anthropic

        started = time.monotonic()
        try:
            try:
                response = self._send(instructions, message, answer_type)
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as error:
                if isinstance(error, anthropic.APITimeoutError) or time.monotonic() - started > QUICK_S:
                    raise
                time.sleep(AGAIN_S)
                response = self._send(instructions, message, answer_type)
        except anthropic.AuthenticationError as error:
            raise PlannerFailed("Claude did not accept the sign-in") from error
        except TypeError as error:  # what the SDK raises when it finds no sign-in at all
            if "authentication" not in str(error):
                raise
            raise PlannerFailed("Nobody is signed in to Claude on this computer") from error
        except anthropic.AnthropicError as error:
            raise PlannerFailed(claude_failed(error)) from error
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise PlannerFailed(f"Claude stopped without an answer ({response.stop_reason})")
        self.answered_by.append(getattr(response, "model", self.model))
        return response.parsed_output

    def _send(self, instructions: str, message: str, answer_type: type[BaseModel]):
        return self.client.beta.messages.parse(
            model=self.model, max_tokens=8000, system=instructions,
            messages=[{"role": "user", "content": message}],
            output_format=answer_type, output_config={"effort": self.effort},
            # if a safety filter declines, the API retries on another Claude model instead of failing
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )


class KeyReader:
    """Answers every report exactly as the mission's key says: the case file a perfect reader would write, and no
    more, since it knows nothing a report has not said yet. It is the ceiling for any reader, not a model, and it
    takes `answer_s` of flight time to answer, about what a fast model takes. A mission without a key gets nothing."""

    name = "perfect reader"
    answer_s = 20.0

    def __init__(self, key: dict | None = None) -> None:
        self.key = key or {}

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        new = message.partition("\nEARLIER REPORTS\n" if "\nEARLIER REPORTS\n" in message else "\nPEOPLE\n")[0]
        numbers = [int(n) for n in re.findall(r"^Report (\d+), ", new, re.MULTILINE)]
        answer = {"thought": f"The key for report{'s' if len(numbers) != 1 else ''} {', '.join(map(str, numbers)) or 'none'}.",
                  "retract": [], "people": [], "targets": [], "ground": [], "cleared": [],
                  **({"look_up": None} if "look_up" in answer_type.model_fields else {})}
        for number in numbers:
            key, source = self.key.get(number) or self.key.get(str(number)) or {}, str(number)
            answer["retract"] += [str(n) for n in key.get("retract", ())]
            answer["people"] += [{**p, "source": source} for p in key.get("people", ())]
            answer["targets"] += [{**t, "source": source} for t in key.get("targets", ())]
            answer["cleared"] += [{"place": place, "source": source} for place in key.get("cleared", ())]
        return answer_type.model_validate(answer)


class OpenModelPlanner:
    """Any open model behind a server that speaks the OpenAI chat format: vLLM, Ollama, LM Studio, llama.cpp.

    The prompt, the answer format and the rest of the system are exactly the ones Claude gets."""

    def __init__(self, model: str, url: str, name: str | None = None, key_env: str | None = None,
                 timeout_s: float = 60.0, max_tokens: int = 1500, **extra) -> None:
        """`extra` is added to every request, for settings only some servers have."""
        self.model, self.url, self.name = model, url.rstrip("/"), name or model
        self.key_env, self.timeout_s, self.max_tokens, self.extra = key_env, timeout_s, max_tokens, extra

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]):
        """One question, answered in the given form."""
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": message}]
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
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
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
