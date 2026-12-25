"""An answer of the agent that changes nothing, for tests to fill in."""

from lookout.search.answer import Answer


def nothing(thought: str = "") -> Answer:
    return Answer(thought=thought, retract=[], people=[], targets=[], ground=[], cleared=[])
