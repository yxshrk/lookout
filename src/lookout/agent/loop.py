"""The agent: a language model in a loop, that keeps the search up to date.

    wait for news --> think --> update the search --+
          ^             |  ^                        |    until the drone lands
          |             v  |                        |
          |           look up (before take-off)     |
          +-----------------------------------------+

One step is one call of the model. It reads what is new and how the search
stands (step.py) and answers with one form: who is missing, where they might
be, what turned out wrong (casefile.py). Code checks the answer and puts it on
the map, and the drone's own planner turns that into flight.

The drone never waits for any of this. It flies and searches while the agent
thinks, a late answer is still useful, and if a step fails the drone goes on
with the targets it has. No report waits for more than one question without an
answer: then the keyword rules read it, and every new report too. They read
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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from mcp import Client

from ..drone.onboard import Onboard, Rules
from ..drone.strategies import Report, Strategy
from ..simulator.sim import Drone
from ..vision.detect import Detector
from ..vision.scout import Scout
from .casefile import form
from .drone_server import MissionControl, build_server
from .intel import Intel
from .planners import Planner, PlannerFailed, RuleReader
from .step import PROMPT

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
    ask_at: float | None  # when in the flight the model is asked again. None: when there is news, or after a short pause


IN_COMMAND = {"failed": 0, "rules_read": [], "ask_at": None}  # the model's last try was answered


class Refused(Exception):
    """A tool said no. The message says why."""


Call = Callable[..., Awaitable[Any]]
Emit = Callable[..., None]


def build_graph(call: Call, planner: Planner, emit: Emit = lambda kind, **data: None,
                next_report: Callable[[], Awaitable[None]] | None = None):
    """`call(tool, **arguments)` reaches the MCP server; it raises Refused when a tool declines. `next_report()`
    returns when a new report arrives, which is how one cuts into a step."""
    spare = RuleReader()

    async def wait_for_news(state: State) -> dict:
        return {"news": await call("wait_for_news", at=state["ask_at"]), "notes": [], "answer": None}

    async def think(state: State) -> dict:
        """One try: ask the model once, or let the keyword rules answer for it."""
        news, notes = state["news"], state["notes"]
        unread = not set(news["new_reports"]) <= set(state["rules_read"])  # by the model and by the rules
        if not unread and news["time"] < (state["ask_at"] or 0):
            return {"answer": None}  # nothing in it for the rules, and too early to ask the model
        answer_type = form(news["places"], news["reports"], news["sightings"], news["visits"],
                           look_up=news["on_ground"] and len(notes) < MAX_LOOKUPS)
        message = news["message"] + ("\n\nFROM THE TEAM'S NOTES\n" + "\n".join(notes) if notes else "")
        clock = asyncio.get_running_loop().time
        started = clock()

        def rules_read() -> dict:
            """The step as the keyword rules answer it. Its news holds every report the model has left unread."""
            answer = spare.ask(PROMPT, message, answer_type).model_dump()
            return {"answer": answer, "seconds": round(clock() - started, 2), "rules_read": news["new_reports"]}

        if unread and state["failed"]:  # the rules first: no report waits for a model that may be gone for good
            return {**rules_read(), "ask_at": news["time"]}  # and then the model, at once
        # a report cuts into a step that holds none, and into one whose reports the rules have read already
        cut_in = asyncio.ensure_future(next_report()) if next_report and not unread else None
        try:
            emit("thinking")
            asking = asyncio.ensure_future(asyncio.to_thread(planner.ask, PROMPT, message, answer_type))
            await asyncio.wait({asking, *([cut_in] if cut_in else [])}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if cut_in:
                cut_in.cancel()
        if not asking.done():  # a report has arrived: this thought is about old news
            asking.add_done_callback(lambda done: done.exception())  # whatever it comes to, nobody is waiting
            emit("dropped", why="a new report came in")
            return {"answer": None}
        try:
            answer = asking.result().model_dump()
        except PlannerFailed as why:
            emit("no_answer", why=str(why))
        else:
            if state["failed"]:
                emit("handed_back", to=planner.name)
            return {"answer": answer, "seconds": round(clock() - started, 2), **IN_COMMAND}
        failed = state["failed"] + 1
        if failed >= TRIES * MAX_FAILURES:
            flown = 0 if news["on_ground"] else clock() - started  # while a model thinks, the drone flies in real time
            ask_at = news["time"] + flown + ASK_AGAIN_S
        else:
            ask_at = news["time"] if failed % TRIES else None  # once more at once, or after a pause
        if failed == 1:
            emit("handed_over", to=spare.name)
        return {"answer": None, **(rules_read() if unread else {}), "failed": failed, "ask_at": ask_at}

    async def look_up(state: State) -> dict:
        query, news = state["answer"]["look_up"], state["news"]
        try:
            found = await call("search_notes", query=query)
        except Refused as why:  # the drone has taken off meanwhile, so the next form no longer offers this
            found, text = [], f"Not possible: {why}"
            news = {**news, "on_ground": False}
        else:
            text = "\n".join(f"- {f['title']}: {f['text']}" for f in found) or "Nothing found."
        emit("looked_up", query=query, titles=[f["title"] for f in found])
        return {"news": news, "notes": [*state["notes"], f'For "{query}":\n{text}']}

    async def update_search(state: State) -> dict:
        answer = {k: v for k, v in state["answer"].items() if k != "look_up"}
        applied = await call("update_search", **answer, stand_in=state["failed"] > 0)
        emit("decision", **answer, refused=applied["refused"], seconds=state["seconds"], on_ground=state["news"]["on_ground"])
        return {}

    def after_wait(state: State) -> str:
        return END if state["news"]["landed"] else "think"

    def after_think(state: State) -> str:
        answer = state["answer"]
        return "wait_for_news" if answer is None else "look_up" if answer.get("look_up") else "update_search"

    graph = StateGraph(State)
    for node in (wait_for_news, think, look_up, update_search):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "wait_for_news")
    graph.add_conditional_edges("wait_for_news", after_wait, ["think", END])
    graph.add_conditional_edges("think", after_think, ["wait_for_news", "look_up", "update_search"])
    graph.add_edge("look_up", "think")
    graph.add_edge("update_search", "wait_for_news")
    return graph.compile()


async def command(control: MissionControl, planner: Planner, emit: Emit = lambda kind, **data: None) -> State:
    """Run the agent against one flight, from the plan before take-off until the drone has landed."""
    async with Client(build_server(control)) as server:

        async def call(tool: str, **arguments):
            answer = await server.call_tool(tool, arguments)
            if answer.is_error:
                raise Refused(answer.content[0].text.removeprefix(f"Error executing tool {tool}: "))
            found = answer.structured_content
            return found["result"] if set(found) == {"result"} else found  # plain values arrive wrapped

        graph = build_graph(call, planner, emit, control.next_report)
        return await graph.ainvoke(IN_COMMAND, {"recursion_limit": 1000})


async def fly_mission(control: MissionControl, planner: Planner | None, emit: Emit = lambda kind, **data: None) -> None:
    """Fly one mission with the agent reading the reports, or with the drone on its own if there is no planner."""
    flight = asyncio.create_task(control.fly(agent=planner is not None))
    await asyncio.sleep(0)  # so that what is known before take-off has been delivered
    failure = None
    try:
        if planner is not None:
            agent = asyncio.create_task(command(control, planner, emit))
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
                emit("agent_lost", why=f"{type(failure).__name__}: {failure}")
            control.release()
        await flight
    finally:
        flight.cancel()
    if failure:
        raise failure


@dataclass
class AgentStrategy(Strategy):
    """The agent as a search strategy, so it runs in the same benchmark as the sweeps."""

    planner: Planner | None = field(default_factory=RuleReader)
    intel: Intel | None = None
    rules: Rules = Rules()
    scout: Scout | None = None
    label: str | None = None
    missing: int = 1
    answer_s: float | None = None

    @property
    def name(self) -> str:
        return self.label or (f"agent ({self.planner.name})" if self.planner else "drone on its own")

    def run(self, drone: Drone, detector: Detector) -> list[Report]:
        onboard = Onboard(drone, detector, self.rules, scout=self.scout, missing=self.missing)
        self.control = MissionControl(onboard, self.intel or Intel("People are missing."), answer_s=self.answer_s)
        asyncio.run(fly_mission(self.control, self.planner))
        return self.control.reports
