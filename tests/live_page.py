"""Runs the live page's own scripts over the events of a flight, to test what the page says about it."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node, as GitHub's test machines have")


def told(flight: list[dict]) -> dict:
    """The trace, the table of areas, what the page said the drone was doing after each event, and the lines of each
    answer that it counts as done."""
    script = Path(__file__).with_name("live_page.js")
    done = subprocess.run(["node", script], input=json.dumps(flight), capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    said = json.loads(done.stdout)
    words = [*said["trace"], *said["doing"], *(cell for row in said["areas"] for cell in row)]
    assert [text for text in words if "undefined" in text or "NaN" in text] == []
    return said
