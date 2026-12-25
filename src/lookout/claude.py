"""How the code talks to Claude. Two parts do: the commander (agent/commanders.py) and the second look
(vision/judge.py)."""

from __future__ import annotations

from pydantic import BaseModel

CLAUDE = "claude-sonnet-5-5"  # what models.toml flies with too


class NoAnswer(RuntimeError):
    """Claude replied, but without an answer that can be used."""


class Claude:
    """One of Claude's models, asked one question at a time. Needs `ant auth login` or ANTHROPIC_API_KEY."""

    def __init__(self, model: str, effort: str, timeout_s: float, retries: int, client=None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=timeout_s, max_retries=retries)
        self.client, self.model, self.effort = client, model, effort
        self.answered_by: list[str] = []  # the model that really gave each answer: a fallback can be another one
        self.usage: list = []  # what each reply cost, in tokens

    def ask(self, instructions: str, content: str | list[dict], form: type[BaseModel]) -> BaseModel:
        """The answer, in the given form. Raises NoAnswer, or whatever error the client gives."""
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=8000,
            system=instructions,
            messages=[{"role": "user", "content": content}],
            output_format=form,
            output_config={"effort": self.effort},
            # if a safety filter declines, the API retries on another Claude model instead of failing
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        self.usage.append(response.usage)
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise NoAnswer(f"Claude stopped without an answer ({response.stop_reason})")
        self.answered_by.append(response.model)
        return response.parsed_output


def in_words(error: Exception) -> str:
    """What went wrong with a call to Claude. The client raises the same error for a connection that never opened as for
    an answer that took too long, and only its cause tells the line's fault from the model's. A line that goes dead
    while the answer is awaited looks like a slow model from here, and counts as one."""
    import anthropic

    if isinstance(error, NoAnswer):
        return str(error)
    cause = type(error.__cause__).__name__ if error.__cause__ else type(error).__name__
    no_line = ("ConnectTimeout", "WriteTimeout", "PoolTimeout")
    slow = isinstance(error, anthropic.APITimeoutError) and cause not in no_line
    if isinstance(error, anthropic.APIConnectionError) and not slow:
        return f"No connection to Claude ({cause})"
    return f"Claude could not answer ({type(error).__name__})"
