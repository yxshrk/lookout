"""Who can command the search: the models that read the reports, kept apart from the loop that asks them (loop.py).

A commander is asked one question at a time: instructions, a message, and the form the answer has to fit. It never sees
a photo and it cannot fly the drone. Any model can sit here: Claude, or an open model behind an OpenAI-style server.
RuleCommander uses no language model at all and is what the others have to beat. KeyCommander is told the right answers
and is the most any of them could reach.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from pydantic import BaseModel, ValidationError

from ..claude import CLAUDE, Claude, NoAnswer, in_words
from .intel import words

# an error that Claude's side or the line gives this soon is tried once more, this much later
QUICK_S, AGAIN_S = 5.0, 1.0


class Commander:
    """Anything that can read the reports."""

    name: str
    answer_s: float | None = None  # seconds of flight an answer takes; None for as long as it really takes

    @property
    def answered_by(self) -> list[str]:
        """The model that really gave each answer, where that can be another one than was asked."""
        return []

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        """One question, answered in the given form. Raises CommanderFailed if no usable answer comes."""
        raise NotImplementedError


class CommanderFailed(RuntimeError):
    """The model gave no usable answer. The drone carries on with the targets it has."""


def _new_part(message: str) -> str:
    """The part of a message that holds the new reports (see step.py for its headings)."""
    return message.partition("\nEARLIER REPORTS\n" if "\nEARLIER REPORTS\n" in message else "\nPEOPLE\n")[0]


class RuleCommander(Commander):
    """Makes every place a new report names word for word a possible target, for nobody in particular. It cannot
    tell who a report is about, what a description refers to, who is right, or when a report takes another back."""

    name = "fixed rules"

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        places = [line.split(":", 1)[0] for line in message.rsplit("\nPLACES\n", 1)[-1].splitlines() if ":" in line]
        targets = []
        for number, text in re.findall(r'^Report (\d+), [^\n]*?: "(.*)"$', _new_part(message), re.MULTILINE):
            said = set(words(text))
            targets += [
                {"person": "others", "place": place, "strength": "possible", "source": number}
                for place in places
                if set(words(place)) <= said
            ]
        named = ", ".join(t["place"] for t in targets)
        return answer_type.model_validate(
            {
                "thought": f"A report names {named}." if named else "No place is named.",
                "retract": [],
                "people": [],
                "targets": targets,
                "ground": [],
                "cleared": [],
                **({"look_up": None} if "look_up" in answer_type.model_fields else {}),
            }
        )


class ClaudeCommander(Commander):
    """Reads the reports with Claude."""

    def __init__(self, model: str = CLAUDE, effort: str = "low", client=None, name: str = "Claude") -> None:
        # a late answer is worth little to a flying drone, so the client does not try again by itself
        self.claude, self.name = Claude(model, effort, timeout_s=45.0, retries=0, client=client), name

    @property
    def answered_by(self) -> list[str]:
        return self.claude.answered_by

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        import anthropic

        started = time.monotonic()
        try:
            try:
                return self.claude.ask(instructions, message, answer_type)
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as error:
                if isinstance(error, anthropic.APITimeoutError) or time.monotonic() - started > QUICK_S:
                    raise
                time.sleep(AGAIN_S)
                return self.claude.ask(instructions, message, answer_type)
        except anthropic.AuthenticationError as error:
            raise CommanderFailed("Claude did not accept the sign-in") from error
        except TypeError as error:  # what the SDK raises when it finds no sign-in at all
            if "authentication" not in str(error):
                raise
            raise CommanderFailed("Nobody is signed in to Claude on this computer") from error
        except (anthropic.AnthropicError, NoAnswer) as error:
            raise CommanderFailed(in_words(error)) from error


class KeyCommander(Commander):
    """Answers every report exactly as the mission's key says: the case file a perfect reader would write, and no
    more, since it knows nothing a report has not said yet. It is no model, and it takes `answer_s` of flight
    time to answer. That is longer than Claude needs (3.5 s on average), so a fast reader could do slightly better. A
    mission without a key gets nothing."""

    name = "perfect reader"
    answer_s = 20.0

    def __init__(self, key: dict | None = None) -> None:
        self.key = key or {}

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        numbers = [int(n) for n in re.findall(r"^Report (\d+), ", _new_part(message), re.MULTILINE)]
        read = ", ".join(map(str, numbers)) or "none"
        answer = {
            "thought": f"The key for report{'s' if len(numbers) != 1 else ''} {read}.",
            "retract": [],
            "people": [],
            "targets": [],
            "ground": [],
            "cleared": [],
            **({"look_up": None} if "look_up" in answer_type.model_fields else {}),
        }
        for number in numbers:
            key, source = self.key.get(number) or self.key.get(str(number)) or {}, str(number)
            answer["retract"] += [str(n) for n in key.get("retract", ())]
            answer["people"] += [{**p, "source": source} for p in key.get("people", ())]
            answer["targets"] += [{**t, "source": source} for t in key.get("targets", ())]
            answer["cleared"] += [{"place": place, "source": source} for place in key.get("cleared", ())]
        return answer_type.model_validate(answer)


class OpenModelCommander(Commander):
    """Any open model behind a server that speaks the OpenAI chat format: vLLM, Ollama, LM Studio, llama.cpp.

    The prompt, the answer format and the rest of the system are exactly the ones Claude gets."""

    def __init__(
        self,
        model: str,
        url: str,
        name: str | None = None,
        key_env: str | None = None,
        timeout_s: float = 60.0,
        max_tokens: int = 1500,
        **extra,
    ) -> None:
        """`extra` is added to every request, for settings only some servers have."""
        self.model, self.url, self.name = model, url.rstrip("/"), name or model
        self.key_env, self.timeout_s, self.max_tokens, self.extra = key_env, timeout_s, max_tokens, extra

    def ask(self, instructions: str, message: str, answer_type: type[BaseModel]) -> BaseModel:
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": message}]
        for _ in range(2):  # one chance to correct an answer that does not fit the format
            text = self._ask(messages, answer_type.model_json_schema())
            try:
                return answer_type.model_validate_json(text[text.find("{") : text.rfind("}") + 1])
            except ValidationError as error:
                wrong = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}" for e in error.errors()[:3])
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That does not fit: {wrong}. Answer again."},
            ]
        raise CommanderFailed(f"{self.name} gave an answer that does not fit the format")

    def _ask(self, messages: list[dict], schema: dict) -> str:
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
            **self.extra,
        }
        headers = {"Content-Type": "application/json"}
        if self.key_env and os.environ.get(self.key_env):
            headers["Authorization"] = f"Bearer {os.environ[self.key_env]}"
        request = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(data).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.load(response)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            raise CommanderFailed(f"{self.name} refused the request ({error.code})") from error
        except (OSError, ValueError, KeyError, IndexError) as error:
            raise CommanderFailed(f"{self.name} could not answer ({type(error).__name__})") from error
