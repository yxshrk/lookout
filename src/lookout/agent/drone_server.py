"""The mission as one MCP server: the only way an agent reaches the search.

It has three tools, and none of them flies the drone:

    wait_for_news   lets the drone fly until something is worth a thought, and returns it in words
    update_search   takes the agent's answer: who is missing, where they might be, what was wrong
    search_notes    asks the rescue team's notes a question, before take-off only

Photos never leave the drone. The agent gets places, what covers them, and
who was seen, as text. Every answer is checked, and a line that cannot be
used comes back with the reason. No tool reveals where the people really are.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..search.answer import Answer, Cleared, GroundReading, PersonChange, Target
from .mission_control import Applied, Found, MissionControl, News, NotNow

INSTRUCTIONS = """\
The search for missing people with one drone that flies itself. You cannot steer it. It goes wherever a
find is most likely for each second of battery, given who is missing and where reports put them, and it always gets
home. Your part is to keep that up to date: call wait_for_news, read what it returns, answer with update_search, and
repeat until the drone has landed."""


def build_server(control: MissionControl) -> MCPServer:
    server = MCPServer("lookout", instructions=INSTRUCTIONS, log_level="CRITICAL")

    # async on purpose: they run one at a time on the event loop, and one search has one state

    @server.tool()
    async def wait_for_news(at: float | None = None) -> News:
        """Let the drone fly until something is worth a thought: a new report, the end of a visit to one of your
        targets (also when nobody was seen), a sighting that may be one of the missing, or lines of your last
        answer that were refused. Reports that got no answer come back too, after a short pause. With `at`, a moment
        of the flight in seconds, it returns then at the latest, and a drone still on the ground takes off. Returns
        the news and the state of the search as one message to read."""
        return await control.wait(at)

    @server.tool()
    async def update_search(
        thought: str,
        retract: list[str],
        people: list[PersonChange],
        targets: list[Target],
        ground: list[GroundReading],
        cleared: list[Cleared],
        stand_in: bool = False,
    ) -> Applied:
        """Change who is being looked for, where, and whether the reading of the ground there can be trusted. Every
        list holds changes only and may be empty. Each line names the report, sighting or visit it rests on.
        `stand_in`: somebody else answers while you are away, so the news stays unread for you. Returns the lines
        that were refused, with the reason."""
        answer = Answer(
            thought=thought, retract=retract, people=people, targets=targets, ground=ground, cleared=cleared
        )
        try:
            return await control.update(answer, stand_in)
        except NotNow as why:
            raise ToolError(str(why)) from why

    @server.tool()
    async def search_notes(query: str) -> list[Found]:
        """Before take-off only: search the rescue team's notes, such as how lost people behave. Returns the best
        few matches."""
        try:
            return control.search_notes(query)
        except NotNow as why:
            raise ToolError(str(why)) from why

    return server
