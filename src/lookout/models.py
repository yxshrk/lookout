"""Puts the models named in models.toml into their three places.

    commander   reads the reports: who is missing, and where  agent/commanders.py
    high        says what covers the ground, from high up    vision/scout.py
    low         finds people, from low down                  vision/detect.py
    judge       a second look at spots `low` was unsure of   vision/judge.py

Each place takes anything with the right method, so models can be swapped and
compared one at a time while everything else stays the same.
"""

from __future__ import annotations

import importlib.util
import json
import tomllib
import urllib.request
from pathlib import Path

from .agent.commanders import ClaudeCommander, Commander, KeyCommander, OpenModelCommander, RuleCommander
from .paths import MODELS, ROOT
from .simulator.detector import StubbornDetector
from .simulator.scene import Scene
from .vision.detect import Detector
from .vision.scout import ByDetail, ColourScout, Scout
from .vision.sight import Sight

ROLES = ("commander", "high", "low", "judge")


def read(file: Path = MODELS) -> dict[str, dict[str, dict]]:
    """role -> name -> settings."""
    choices = tomllib.loads(file.read_text())
    if set(choices) != set(ROLES) or not all(choices.values()):
        raise ValueError(f"{file} needs at least one entry for each of: {', '.join(ROLES)}")
    for role, entries in choices.items():
        for name, entry in entries.items():
            if entry.get("provider") not in BUILDERS[role] or "label" not in entry:
                raise ValueError(
                    f"{file}: {role}.{name} needs a label and a provider out of {', '.join(BUILDERS[role])}"
                )
    return choices


def commander(entry: dict, key: dict | None = None) -> Commander | None:
    """`key` holds the mission's right answers, and only the perfect reader sees it."""
    return BUILDERS["commander"][entry["provider"]](_settings(entry), key)


def high(entry: dict) -> Scout | None:
    return BUILDERS["high"][entry["provider"]](_settings(entry))


def low(entry: dict, scene: Scene, seed: int = 0) -> Detector:
    """`seed` is the luck of the simulated detector; a trained one ignores it."""
    return BUILDERS["low"][entry["provider"]](_settings(entry), scene, seed)


def judge(entry: dict):
    """A judge for unsure spots, or None."""
    return BUILDERS["judge"][entry["provider"]](_settings(entry))


def _claude_judge(s: dict):
    from .vision.judge import ClaudeJudge

    return ClaudeJudge(
        s["model"],
        s.get("effort", "low"),
        floor=s.get("floor", 0.20),
        sight=Sight(tuple((float(size), float(share)) for size, share in s["sees"])),
        others_in=s["others_in"],
    )


def _settings(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if k != "provider"}


def _open_model(s: dict, key: dict | None) -> Commander:
    return OpenModelCommander(name=s.pop("label"), **s)


def _trained(s: dict, scene: Scene, seed: int) -> Detector:
    from .vision.trained_detector import TrainedDetector  # needs PyTorch

    sight = Sight(tuple((float(size), float(share)) for size, share in s.get("sees", ())))
    return TrainedDetector(ROOT / s["checkpoint"], s.get("threshold", 0.5), sight=sight)


def _ground(s: dict) -> Scout:
    from .vision.ground import GroundScout  # needs PyTorch

    trained = GroundScout.load(ROOT / s["checkpoint"])
    return ByDetail(trained, ColourScout(), s["limit"]) if "limit" in s else trained


BUILDERS = {
    "commander": {
        "anthropic": lambda s, key: ClaudeCommander(s["model"], s.get("effort", "low"), name=s["label"]),
        "open": _open_model,
        "rules": lambda s, key: RuleCommander(),
        "key": lambda s, key: KeyCommander(key),
        "none": lambda s, key: None,
    },
    "high": {"colour": lambda s: ColourScout(), "ground": _ground, "none": lambda s: None},
    "low": {"simulated": lambda s, scene, seed: StubbornDetector(scene, seed), "rfdetr": _trained},
    "judge": {"anthropic": _claude_judge, "none": lambda s: None},
}


def signed_in() -> bool:
    """Whether the Claude client finds a key or a sign-in on this computer. It does not check that it works."""
    try:
        import anthropic

        client = anthropic.Anthropic()
    except Exception:  # not installed, or a sign-in on disk that cannot be read
        return False
    return bool(client.api_key or client.auth_token or client.credentials)


def problem(entry: dict) -> str | None:
    """Why this model cannot be used right now, or None if nothing speaks against it."""
    if entry["provider"] == "open":
        try:
            with urllib.request.urlopen(f"{entry['url'].rstrip('/')}/models", timeout=1.0) as answer:
                served = {m["id"] for m in json.load(answer)["data"]}
        except (OSError, ValueError, KeyError):
            return "server not running"
        return None if entry["model"] in served else "not downloaded"
    if entry["provider"] == "anthropic":
        return None if signed_in() else "nobody is signed in"
    if entry["provider"] in ("rfdetr", "ground"):
        if not (ROOT / entry["checkpoint"]).exists():
            return "not trained yet"
        return None if importlib.util.find_spec("rfdetr") else "needs the detector extra"
    return None
