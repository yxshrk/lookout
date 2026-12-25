from dataclasses import fields
from functools import cache
from typing import get_type_hints

import numpy as np
import pytest

from lookout.simulator.scene import Placed, Scene


def blank_scene(width_m=120.0, height_m=90.0, gsd=0.04, persons=(), decoys=()) -> Scene:
    h, w = round(height_m / gsd), round(width_m / gsd)
    image = np.full((h, w, 3), 100, np.uint8)
    return Scene("blank", image, gsd, list(persons), list(decoys))


@pytest.fixture
def scene() -> Scene:
    return blank_scene(persons=[Placed(30, 20, 1.7, 0.5), Placed(90, 70, 0.6, 0.5)])


@cache
def _types_of(event_class) -> dict:
    """A strict checker for each field of an event, from the types in events.py."""
    adapter = pytest.importorskip("pydantic").TypeAdapter
    hints = get_type_hints(event_class)
    return {field.name: adapter(hints[field.name]) for field in fields(event_class)}


def checked(event) -> tuple[str, dict]:
    """An event's kind and fields, once every field has been found to have the type that events.py gives it."""
    for name, type_ in _types_of(type(event)).items():
        type_.validate_python(getattr(event, name), strict=True)
    return event.kind, event.data()
