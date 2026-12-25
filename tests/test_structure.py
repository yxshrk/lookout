"""The code's own rules: which part may import which, and that every import finds what it names."""

import ast
import importlib
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
CODE = ROOT / "src/lookout"
LAYERS = [  # each may import only from the rows below it
    {"__main__"},
    {"cli"},
    {"web"},
    {"flight"},
    {"pictures"},
    {"models"},
    {"missions"},
    {"simulator"},  # everything below this row would also fly a real drone, so it must not know the simulator
    {"agent"},
    {"drone"},
    {"search", "training"},  # these two know nothing of each other
    {"vision"},
    {"events", "claude", "aircraft"},
    {"geometry", "paths"},
]
ROW = {part: row for row, parts in enumerate(LAYERS) for part in parts}


def imports(path: Path) -> list[tuple[str, str, int]]:
    """(module, name, line) of everything of ours that a file imports, inside functions too."""
    package = ["lookout", *path.relative_to(CODE).parent.parts] if CODE in path.parents else []
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            if module.split(".")[0] in ("lookout", "experiments"):
                found += [(module, alias.name, node.lineno) for alias in node.names]
        elif isinstance(node, ast.Import):
            ours = [alias.name for alias in node.names if alias.name.split(".")[0] in ("lookout", "experiments")]
            found += [(*name.rpartition(".")[::2], node.lineno) for name in ours if "." in name]
    return found


def private_parts(path: Path) -> list[tuple[str, int]]:
    """(name, line) of every `thing._name` in a file that the file does not define itself."""
    tree = ast.parse(path.read_text())
    uses = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr.startswith("_")]
    own = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    own |= {node.attr for node in uses if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")}
    return [(node.attr, node.lineno) for node in uses if node.attr not in own and not node.attr.startswith("__")]


def part_of(module: str, name: str) -> str:
    """The folder or file directly under src/lookout that an import reaches."""
    return module.split(".")[1] if "." in module else name


def test_each_part_imports_only_from_the_ones_below_it():
    wrong = []
    for path in sorted(CODE.rglob("*.py")):
        mine = path.relative_to(CODE).with_suffix("").parts[0]
        if mine == "__init__":
            continue
        for module, name, line in imports(path):
            other = part_of(module, name)
            if other != mine and (ROW[other] <= ROW[mine]):
                wrong.append(f"{path.relative_to(CODE)}:{line} imports {other}")
    assert not wrong, "\n".join(wrong)


def test_no_part_uses_what_another_keeps_to_itself():
    private = []
    for path in [*CODE.rglob("*.py"), *(ROOT / "experiments").rglob("*.py"), *(ROOT / "tests").glob("*.py")]:
        names = [(name, line) for _, name, line in imports(path) if name.startswith("_") and not name.startswith("__")]
        private += [f"{path.relative_to(ROOT)}:{line} {name}" for name, line in names + private_parts(path)]
    assert not private, "\n".join(private)


def test_every_import_finds_what_it_names(monkeypatch):
    """Most imports inside a function run only with a trained model or a real mission, so a name that has moved would
    not show in any other test."""
    monkeypatch.syspath_prepend(str(ROOT))
    for path in [*CODE.rglob("*.py"), *(ROOT / "experiments").rglob("*.py"), *(ROOT / "tests").glob("*.py")]:
        for module, name, line in imports(path):
            try:
                there = importlib.import_module(module)
            except ModuleNotFoundError as error:
                assert not (error.name or "").startswith(("lookout", "experiments")), f"{path}:{line}: {error}"
                continue  # it needs a package that is not installed here, such as PyTorch
            if not hasattr(there, name):
                importlib.import_module(f"{module}.{name}")


def test_every_file_named_in_a_comment_is_there():
    """A name counts from the folder it is written in, from src/lookout, or from the top of the project."""
    lost = []
    for path in [*CODE.rglob("*.py"), *(ROOT / "experiments").rglob("*.py")]:
        with path.open("rb") as file:
            words = [t for t in tokenize.tokenize(file.readline) if t.type in (tokenize.COMMENT, tokenize.STRING)]
        for token in words:
            for name in re.findall(r"(?<![\w./])([a-z_]+(?:/[a-z_]+)*\.py)\b", token.string):
                if not any((folder / name).exists() for folder in (path.parent, CODE, ROOT)):
                    lost.append(f"{path.relative_to(ROOT)}:{token.start[0]} {name}")
    assert not lost, "\n".join(lost)


def test_the_readme_lists_every_file_of_the_code_and_every_link_in_the_docs_leads_somewhere():
    listed, folder = set(), ""
    text = (ROOT / "README.md").read_text()
    for line in text[text.index("\nsrc/lookout/\n") :].splitlines():
        if inside := re.match(r"  (\w+/)$", line):
            folder = inside[1]
        elif file := re.match(r"  (  )?(\w+\.py) ", line):
            listed.add((folder if file[1] else "") + file[2])
    there = {str(path.relative_to(CODE)) for path in CODE.rglob("*.py") if not path.name.startswith("__")}
    assert listed == there
    for page in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), ROOT / "experiments/README.md"]:
        for link in re.findall(r"\]\((?!https?:|#|mailto:)([^)#\s]+)", page.read_text()):
            assert (page.parent / link).exists(), f"{page.name}: {link}"


@pytest.mark.parametrize("command", [[], ["watch"], ["bench"], ["demo"]])
def test_the_command_line_starts_from_any_folder(command, tmp_path):
    run = subprocess.run(
        [sys.executable, "-m", "lookout", *command, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert run.returncode == 0, run.stderr
