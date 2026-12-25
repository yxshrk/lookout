"""The agent: a language model in a loop, that keeps the search up to date.

    wait for news --> think --> update the search --+
          ^             |  ^                        |    until the drone lands
          |             v  |                        |
          |           look up (before take-off)     |
          +-----------------------------------------+

One step is one call of the model. It reads what is new and how the search
stands (step.py) and answers with one form: who is missing, where they might
be, what turned out wrong (search/answer.py). Code checks the answer and puts it on
the map, and the drone's own planner turns that into flight.

The drone never waits for any of this. It flies and searches while the agent
thinks, a late answer is still useful, and if a step fails the drone goes on
with the targets it has. No report waits for more than one question without an
answer, whatever went wrong: then the keyword rules read it, and every new report too. They read
badly, but far better than nobody. The model goes on being asked, and once it
answers it is in command again and reads all it has missed. A new report is
worth dropping any other thought for, so a step that is running for another
reason is started again with the report in it.

Before take-off thinking costs no battery, so there the loop is a full ReAct
loop: the agent can look things up, sees what its answer changed, and corrects
it until nothing is left to change.

The agent reaches the search only through one MCP server (drone_server.py).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from mcp import Client

from .. import events
from ..search.answer import Answer, form
from .commanders import Commander, CommanderFailed, RuleCommander
from .drone_server import build_server
from .mission_control import MissionControl
from .step import PROMPT

LOG = logging.getLogger(__name__)

MAX_LOOKUPS = 2  # per step, before take-off
TRIES = 2  # how often a step is tried: if no answer comes, once more at once
MAX_FAILURES = 3  # steps in a row with no answer. After that the model is asked now and then only, one try at a time
ASK_AGAIN_S = 60.0  # flight time to the next such try. A new report brings it forward


class State(TypedDict, total=False):
    news: dict  # what wait_for_news returned
    notes: list[str]  # what was looked up for this step
    answer: dict | None  # None: no answer came, or a report cut in
    seconds: float
    failed: int  # tries in a row with no answer. After the first the keyword rules read for the model, until it answers
    rules_read: list[int]  # the reports they have read since then, and the model has not
    # when in the flight the model is asked again. None: when there is news, or after a short pause
    ask_at: float | None


IN_COMMAND = {"failed": 0, "rules_read": [], "ask_at": None}  # the model's last try was answered


class Refused(Exception):
    """A tool said no. The message says why."""


Call = Callable[..., Awaitable[Any]]
Question = tuple[str, type[Answer]]  # the message for one step, and the form to answer it with


class _NewReport(Exception):
    """A new report has arrived while the model was thinking about older news."""


class _Steps:
    """What the loop does, one method for each node of the graph."""

    def __init__(
        self, call: Call, commander: Commander, emit: events.Emit, next_report: Callable[[], Awaitable[None]] | None
    ) -> None:
        self.call, self.commander, self.emit, self.next_report = call, commander, emit, next_report
        self.rules = RuleCommander()  # the keyword rules, which read for a model that does not answer

    async def wait_for_news(self, state: State) -> dict:
        return {"news": await self.call("wait_for_news", at=state["ask_at"]), "notes": [], "answer": None}

    async def think(self, state: State) -> dict:
        """One try: ask the model once, or let the keyword rules answer for it."""
        news, failed = state["news"], state["failed"]
        unread = not set(news["new_reports"]) <= set(state["rules_read"])  # by the model and by the rules
        if not unread and news["time"] < (state["ask_at"] or 0):
            return {"answer": None}  # nothing in it for the rules, and too early to ask the model
        question, started = _question(state), _now()
        if unread and failed:
            # the rules first: no report waits for a model that may be gone for good. The model is asked right after
            return {**self._read_by_rules(state, question, started), "ask_at": news["time"]}
        try:
            # a report cuts into a step that holds none, and into one whose reports the rules have read already
            answer = await self._ask(question, stop_for_report=not unread)
        except _NewReport:
            self.emit(events.Dropped("a new report came in"))
            return {"answer": None}
        except CommanderFailed as why:
            self.emit(events.NoAnswer(str(why)))
        except Exception as error:  # a fault in our own code or in the client: the reports still have to be read
            LOG.error("asking the model broke, so the keyword rules read for it", exc_info=error)
            self.emit(events.NoAnswer(f"{type(error).__name__}: {error}"))
        else:
            if failed:
                self.emit(events.HandedBack(self.commander.name))
            return {"answer": answer.model_dump(), "seconds": round(_now() - started, 2), **IN_COMMAND}
        if not failed:
            self.emit(events.HandedOver(self.rules.name))
        read = self._read_by_rules(state, question, started) if unread else {"answer": None}
        return {**read, "failed": failed + 1, "ask_at": _ask_again_at(failed + 1, news, started)}

    async def _ask(self, question: Question, stop_for_report: bool) -> Answer:
        """Ask the model, in a thread of its own so that the drone flies on. Raises _NewReport if one comes in first."""
        self.emit(events.Thinking())
        asking = asyncio.ensure_future(asyncio.to_thread(self.commander.ask, PROMPT, *question))
        report = asyncio.ensure_future(self.next_report()) if stop_for_report and self.next_report else None
        try:
            await asyncio.wait({asking, report} - {None}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if report:
                report.cancel()
        if not asking.done():
            asking.add_done_callback(lambda done: done.exception())  # whatever it comes to, nobody is waiting
            raise _NewReport
        return asking.result()

    def _read_by_rules(self, state: State, question: Question, started: float) -> dict:
        """The step as the keyword rules answer it. Its news holds every report the model has left unread."""
        answer = self.rules.ask(PROMPT, *question).model_dump()
        return {"answer": answer, "seconds": round(_now() - started, 2), "rules_read": state["news"]["new_reports"]}

    async def look_up(self, state: State) -> dict:
        query, news = state["answer"]["look_up"], state["news"]
        try:
            found = await self.call("search_notes", query=query)
        except Refused as why:  # the drone has taken off meanwhile, so the next form no longer offers this
            found, text = [], f"Not possible: {why}"
            news = {**news, "on_ground": False}
        else:
            text = "\n".join(f"- {note['title']}: {note['text']}" for note in found) or "Nothing found."
        self.emit(events.LookedUp(query, [note["title"] for note in found]))
        return {"news": news, "notes": [*state["notes"], f'For "{query}":\n{text}']}

    async def update_search(self, state: State) -> dict:
        answer = {key: value for key, value in state["answer"].items() if key != "look_up"}
        applied = await self.call("update_search", **answer, stand_in=state["failed"] > 0)
        self.emit(
            events.Decision(
                **answer, refused=applied["refused"], seconds=state["seconds"], on_ground=state["news"]["on_ground"]
            )
        )
        return {}


def _now() -> float:
    return asyncio.get_running_loop().time()


def _question(state: State) -> Question:
    """What the model is sent for this step besides the prompt: the message, and the form to answer with."""
    news, notes = state["news"], state["notes"]
    answer_type = form(
        news["places"],
        news["reports"],
        news["sightings"],
        news["visits"],
        look_up=news["on_ground"] and len(notes) < MAX_LOOKUPS,
    )
    return news["message"] + ("\n\nFROM THE TEAM'S NOTES\n" + "\n".join(notes) if notes else ""), answer_type


def _ask_again_at(failed: int, news: dict, started: float) -> float | None:
    """When the model is asked next, after this many tries in a row without an answer."""
    if failed >= TRIES * MAX_FAILURES:
        flown = 0 if news["on_ground"] else _now() - started  # while a model thinks, the drone flies in real time
        return news["time"] + flown + ASK_AGAIN_S
    return news["time"] if failed % TRIES else None  # once more at once, or after a pause


def _after_wait(state: State) -> str:
    return END if state["news"]["landed"] else "think"


def _after_think(state: State) -> str:
    if state["answer"] is None:
        return "wait_for_news"
    return "look_up" if state["answer"].get("look_up") else "update_search"


def build_graph(
    call: Call,
    commander: Commander,
    emit: events.Emit = events.silent,
    next_report: Callable[[], Awaitable[None]] | None = None,
):
    """`call(tool, **arguments)` reaches the MCP server; it raises Refused when a tool declines. `next_report()`
    returns when a new report arrives, which is how one cuts into a step."""
    steps = _Steps(call, commander, emit, next_report)
    graph = StateGraph(State)
    for node in (steps.wait_for_news, steps.think, steps.look_up, steps.update_search):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "wait_for_news")
    graph.add_conditional_edges("wait_for_news", _after_wait, ["think", END])
    graph.add_conditional_edges("think", _after_think, ["wait_for_news", "look_up", "update_search"])
    graph.add_edge("look_up", "think")
    graph.add_edge("update_search", "wait_for_news")
    return graph.compile()


async def command(control: MissionControl, commander: Commander, emit: events.Emit = events.silent) -> State:
    """Run the agent against one flight, from the plan before take-off until the drone has landed."""
    async with Client(build_server(control)) as server:

        async def call(tool: str, **arguments):
            answer = await server.call_tool(tool, arguments)
            if answer.is_error:
                raise Refused(answer.content[0].text.removeprefix(f"Error executing tool {tool}: "))
            found = answer.structured_content
            return found["result"] if set(found) == {"result"} else found  # plain values arrive wrapped

        graph = build_graph(call, commander, emit, control.next_report)
        return await graph.ainvoke(IN_COMMAND, {"recursion_limit": 1000})


async def fly_mission(control: MissionControl, commander: Commander | None, emit: events.Emit = events.silent) -> None:
    """Fly one mission with the agent reading the reports, or with the drone on its own if there is no commander."""
    flight = asyncio.create_task(control.fly(agent=commander is not None))
    await asyncio.sleep(0)  # so that what is known before take-off has been delivered
    failure = None
    try:
        if commander is not None:
            agent = asyncio.create_task(command(control, commander, emit))
            await asyncio.wait({flight, agent}, return_when=asyncio.FIRST_COMPLETED)
            if not agent.done():  # the flight is over or broken, so nothing is left to wait for
                await asyncio.wait({agent}, timeout=1.0)
                agent.cancel()
            try:
                await agent
            except asyncio.CancelledError:
                pass
            except Exception as error:  # whatever happens to the agent, the drone finishes its flight
                failure = error
                while isinstance(failure, ExceptionGroup) and len(failure.exceptions) == 1:
                    failure = failure.exceptions[0]  # the MCP client wraps what went wrong in groups
                emit(events.AgentLost(f"{type(failure).__name__}: {failure}"))
            control.release()
        await flight
    finally:
        flight.cancel()
    if failure:
        raise failure
