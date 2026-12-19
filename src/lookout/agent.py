"""The mission commander: an agent that keeps deciding where the drone should look.

    read the news -> decide -> give orders -> wait for news -+
          ^            |  ^                                  |    until the drone lands
          |            v  |                                  |
          |          look up                                 |
          +--------------------------------------------------+

News is a field report, what the high-altitude model saw in a wide photo, a
person found, or an order done. The drone does not stop for any of this. It
flies, spots people and keeps itself safe (onboard.py) while the agent reads
and thinks, and it carries on by itself if the agent is slow, fails or is cut off.

The agent reaches the world only through two MCP servers (drone_server.py).
"""

from __future__ import annotations

import asyncio
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from mcp import Client

from .detect import Detector
from .drone_server import MissionControl, build_drone_server, build_intel_server
from .intel import Intel
from .onboard import Onboard, Rules
from .planners import Briefing, Decision, Planner, PlannerFailed, RulePlanner, carry_on, spot
from .scout import Scout
from .sim import Drone
from .strategies import Report, Strategy

MAX_LOOKUPS = 2  # per decision
MAX_FAILURES = 3  # in a row, then the drone is left to search by itself
CHECK_IN_S = 75.0  # decide again after this much flying even if nothing has happened


class State(TypedDict, total=False):
    brief: str
    places: list[dict]
    situation: dict
    reports: Annotated[list[str], operator.add]
    new_reports: list[str]
    events: list[str]
    notes: list[str]
    decision: dict
    history: Annotated[list[str], operator.add]
    failures: int
    landed: bool


class Refused(Exception):
    """A tool said no. The message says why."""


Call = Callable[..., Awaitable[Any]]
Emit = Callable[..., None]


def build_graph(call: Call, planner: Planner, emit: Emit = lambda kind, **data: None):
    """`call(tool, **arguments)` reaches the MCP servers; it raises Refused when a tool declines."""

    async def read_news(state: State) -> dict:
        return {"situation": await call("situation"), "notes": []}

    async def decide(state: State) -> dict:
        briefing = Briefing(state["brief"], state["places"], state["situation"], state["reports"], state["new_reports"],
                            state["events"], state["history"], state["notes"],
                            may_look_up=len(state["notes"]) < MAX_LOOKUPS)
        emit("thinking")
        clock = asyncio.get_running_loop().time
        started = clock()
        try:
            decision, failures = await asyncio.to_thread(planner.decide, briefing), 0
            if decision.action == "look_up" and not (briefing.may_look_up and decision.query):
                decision.action = "carry_on"
        except PlannerFailed as why:
            decision, failures = carry_on(f"{why}. The drone carries on by itself."), state["failures"] + 1
        emit("decision", **decision.model_dump(), seconds=round(clock() - started, 2))
        return {"decision": decision.model_dump(), "failures": failures}

    async def look_up(state: State) -> dict:
        query = state["decision"]["query"]
        found = await call("search_intel", query=query)
        emit("looked_up", query=query, titles=[f["title"] for f in found])
        text = "\n".join(f"- {f['title']}: {f['text']}" for f in found) or "Nothing found."
        return {"notes": [*state["notes"], f'For "{query}":\n{text}']}

    async def give_orders(state: State) -> dict:
        """Put the clues on the map first, then the order, so that the drone's own choice already knows them."""
        decision = Decision(**state["decision"])
        done = []

        async def attempt(tool: str, **arguments) -> None:
            try:
                done.append(await call(tool, **arguments))
            except Refused as why:
                done.append(f"refused: {why}")
                emit("refused", why=str(why))

        for report in decision.drop:
            await attempt("drop_report", report=report)
        for clue in decision.clues:
            await attempt("add_clue", report=clue.report, place=spot(clue.side, clue.place), likely=clue.effect == "more likely", trust=clue.trust)
        if decision.action in ("search", "survey"):
            if decision.place:
                await attempt(decision.action, place=spot(decision.side, decision.place))
            else:
                done.append("refused: a search or survey needs a place")
        elif decision.action == "go_home":
            await attempt("return_home")
        return {"history": [f"At {state['situation']['t']:.0f} s: {decision.thought} -> {'; '.join(done) or 'carried on'}"]}

    async def wait_for_news(state: State) -> dict:
        news = await call("wait_for_news", longest_s=CHECK_IN_S)
        return {"events": news["events"], "new_reports": news["reports"], "reports": news["reports"],
                "landed": news["landed"]}

    def after_decide(state: State) -> str:
        return "look_up" if state["decision"]["action"] == "look_up" else "give_orders"

    def after_wait(state: State) -> str:
        return END if state["landed"] or state["failures"] >= MAX_FAILURES else "read_news"

    graph = StateGraph(State)
    for node in (read_news, decide, look_up, give_orders, wait_for_news):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "read_news")
    graph.add_edge("read_news", "decide")
    graph.add_conditional_edges("decide", after_decide, ["look_up", "give_orders"])
    graph.add_edge("look_up", "decide")
    graph.add_edge("give_orders", "wait_for_news")
    graph.add_conditional_edges("wait_for_news", after_wait, ["read_news", END])
    return graph.compile()


async def command(control: MissionControl, planner: Planner, emit: Emit = lambda kind, **data: None) -> State:
    """Run the agent against one flight, from the plan before take-off until the drone has landed."""
    async with Client(build_drone_server(control)) as drone, Client(build_intel_server(control.intel)) as intel:
        owner = {tool.name: client for client in (drone, intel) for tool in (await client.list_tools()).tools}

        async def call(tool: str, **arguments):
            answer = await owner[tool].call_tool(tool, arguments)
            if answer.is_error:
                raise Refused(answer.content[0].text.removeprefix(f"Error executing tool {tool}: "))
            found = answer.structured_content
            return found["result"] if set(found) == {"result"} else found  # plain values arrive wrapped

        first = await call("wait_for_news", longest_s=0)  # what was known before take-off
        start = {"brief": await call("brief"), "places": await call("list_places"), "reports": first["reports"],
                 "new_reports": first["reports"], "events": first["events"], "history": [], "failures": 0, "landed": False}
        return await build_graph(call, planner, emit).ainvoke(start, {"recursion_limit": 1000})


async def fly_mission(control: MissionControl, planner: Planner | None, emit: Emit = lambda kind, **data: None) -> None:
    """Fly one mission with the agent in command, or with the drone on its own if there is no planner."""
    flight = asyncio.create_task(control.fly(agent=planner is not None))
    await asyncio.sleep(0)  # so that what is known before take-off has been delivered
    failure = None
    try:
        if planner is not None:
            try:
                await command(control, planner, emit)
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

    planner: Planner | None = field(default_factory=RulePlanner)
    intel: Intel | None = None
    rules: Rules = Rules()
    scout: Scout | None = None
    label: str | None = None

    @property
    def name(self) -> str:
        return self.label or (f"agent ({self.planner.name})" if self.planner else "drone on its own")

    def run(self, drone: Drone, detector: Detector) -> list[Report]:
        self.control = MissionControl(Onboard(drone, detector, self.rules, scout=self.scout), self.intel or Intel("People are missing."))
        asyncio.run(fly_mission(self.control, self.planner))
        return self.control.reports
