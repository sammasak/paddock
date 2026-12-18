"""fork:check-layer: does a layer branch hold only its own changes? (docs/fork/STACK.md)

    python3 -I fork/check_layer.py NAME [--tip REF] [--base REF] [--layers FILE]
    python3 -I fork/check_layer.py all
    FORK_BASE=stack/4-serving devenv tasks run fork:check-layer   # HEAD (or FORK_HEAD) as a PR into that branch

For layer NAME from fork/layers: the base layer's tip is an ancestor of NAME's tip; the diff base..tip touches only
NAME's `paths` (each file outside them is named with the layer that owns it) and stays within its `budget`; and
`git merge-tree` of the tip with the mirror layer has no conflicts. Whatever `--base` says, the diff from the base
layer's own tip touches no file an upper layer owns. Branch tips are `origin/<branch>`, else the local branch. Prints
one table row per layer; exits 1 when a named layer fails, 2 when it cannot be checked. `all` checks every layer whose
branch exists and fails if any of them does.
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import tomllib


@dataclass(frozen=True)
class Layer:
    name: str
    branch: str
    base: str
    paths: tuple[str, ...]
    files: int
    lines: int


@dataclass(frozen=True)
class Stack:
    mirror: str
    layers: dict[str, Layer]


def load(path: Path) -> Stack:
    data = tomllib.loads(path.read_text())
    layers = {
        d["name"]: Layer(
            d["name"], d["branch"], d["base"], tuple(d["paths"]), d["budget"]["files"], d["budget"]["lines"]
        )
        for d in data["layer"]
    }
    return Stack(data["mirror"], layers)


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def resolve(ref: str, branch: bool = True) -> str | None:
    """A layer branch reads `origin/<branch>` first; a ref given on the command line is taken as it is."""
    for candidate in (f"origin/{ref}", ref) if branch else (ref,):
        r = git("rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}")
        if r.returncode == 0:
            return r.stdout.strip()
    return None


def owner(stack: Stack, path: str, exclude: str) -> str:
    """The other layer with the longest glob matching `path`, or `none`."""
    best = ("none", -1)
    for layer in stack.layers.values():
        if layer.name == exclude:
            continue
        for glob in layer.paths:
            if fnmatch.fnmatchcase(path, glob) and len(glob) > best[1]:
                best = (layer.name, len(glob))
    return best[0]


def above(stack: Stack, name: str) -> set[str]:
    """The layers stacked on `name`, directly or through others."""
    upper: set[str] = set()
    for layer in stack.layers.values():
        base = layer.base
        while base and base != name:
            base = stack.layers[base].base
        if base == name:
            upper.add(layer.name)
    return upper


def check(stack: Stack, name: str, tip_ref: str | None, base_ref: str | None) -> tuple[int, str, list[str]]:
    """(status 0 pass / 1 fail / 2 not checkable, table row, problems)."""
    layer = stack.layers[name]
    tip = resolve(tip_ref, branch=False) if tip_ref else resolve(layer.branch)
    if tip is None:
        return 2, f"| {name} | {layer.branch} | absent | | | | |", [f"{layer.branch}: no such branch"]
    if base_ref:
        base = resolve(base_ref, branch=False)
    else:
        base = resolve(stack.layers[layer.base].branch) if layer.base else None
    if base is None and layer.base:
        return (
            2,
            f"| {name} | {layer.branch} | {tip[:8]} | base absent | | | |",
            [f"base layer {layer.base}: no branch"],
        )
    if base is None:
        base = tip
    problems: list[str] = []
    if git("merge-base", "--is-ancestor", base, tip).returncode != 0:
        problems.append(f"base {base[:8]} is not an ancestor of {tip[:8]}")
    files = lines = 0
    for row in git("diff", "--numstat", "--no-renames", base, tip).stdout.splitlines():
        added, removed, path = row.split("\t", 2)
        files += 1
        lines += (int(added) if added != "-" else 0) + (int(removed) if removed != "-" else 0)
        if not any(fnmatch.fnmatchcase(path, glob) for glob in layer.paths):
            problems.append(f"{path}: outside {name}, owned by {owner(stack, path, name)}")
    declared = resolve(stack.layers[layer.base].branch) if layer.base else None
    if declared is not None:
        upper = above(stack, name)
        for path in git("diff", "--name-only", "--no-renames", f"{declared}...{tip}").stdout.splitlines():
            mine = any(fnmatch.fnmatchcase(path, glob) for glob in layer.paths)
            if not mine and (by := owner(stack, path, name)) in upper:
                problems.append(f"{path}: since {layer.base}, owned by upper layer {by}")
    if files > layer.files or lines > layer.lines:
        problems.append(f"over budget: {files} files / {lines} lines against {layer.files} / {layer.lines}")
    mirror = resolve(stack.layers[stack.mirror].branch)
    conflicts: list[str] = []
    if mirror is not None and name != stack.mirror:
        merged = git("merge-tree", "--write-tree", "--name-only", "--no-messages", mirror, tip)
        if merged.returncode == 1:
            conflicts = merged.stdout.splitlines()[1:]
            problems.extend(f"{path}: conflicts with {stack.mirror}" for path in conflicts)
        elif merged.returncode != 0:
            problems.append(f"merge-tree failed: {merged.stderr.strip()}")
    status = 1 if problems else 0
    row = (
        f"| {name} | {layer.branch} | {tip[:8]} | {files} files, {lines} lines | {layer.files} / {layer.lines} "
        f"| {len(conflicts)} | {'FAIL' if status else 'ok'} |"
    )
    return status, row, problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="a layer, or its branch (a PR's base branch: that layer is checked at --tip)")
    p.add_argument("--tip", help="check this ref as the layer's tip (default: its branch)")
    p.add_argument("--base", help="check against this ref as the base tip (default: the base layer's branch)")
    p.add_argument("--layers", type=Path, default=Path(__file__).resolve().parent / "layers")
    a = p.parse_args(argv)
    stack = load(a.layers)
    by_branch = {layer.branch: layer.name for layer in stack.layers.values()}
    a.name = by_branch.get(a.name.removeprefix("origin/"), a.name)
    if a.name == "all" and (a.tip or a.base):
        print("--tip and --base need one layer, not all", file=sys.stderr)
        return 2
    names = list(stack.layers) if a.name == "all" else [a.name]
    if a.name != "all" and a.name not in stack.layers:
        print(f"no layer {a.name!r}; layers: {', '.join(stack.layers)}", file=sys.stderr)
        return 2
    print("| layer | branch | tip | size vs base | budget | conflicts vs mirror | result |")
    print("|---|---|---|---|---|---|---|")
    worst = 0
    for name in names:
        status, row, problems = check(stack, name, a.tip, a.base)
        print(row)
        for problem in problems:
            print(f"  {name}: {problem}", file=sys.stderr)
        if a.name == "all" and status == 2:
            continue
        worst = max(worst, status)
    return worst


if __name__ == "__main__":
    sys.exit(main())
