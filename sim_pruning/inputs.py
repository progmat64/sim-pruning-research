from __future__ import annotations

import hashlib
import json
import re
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from .config import DEFAULT_PROTOCOL, RunConfig, validate_protocol


class Fact(TypedDict):
    id: str
    relation: str
    answer: str
    prompts: list[str]


HELDOUT_INDEX = 2
PROMPT_TESTS = ((HELDOUT_INDEX, "heldout"), (0, "selection"), (1, "calibration_paraphrase"))
_OTHER_RELATION_CONTROLS = 2

_RESERVED_IDS = {
    "environment",
    "baseline",
    "progress",
    "finished",
    "ig_refinement",
    "ig_refinement_verified",
    "ig_refinement_max_budget_only",
}


@dataclass(frozen=True)
class Inputs:
    protocol: dict[str, Any]
    rows: list[Fact]
    pool: list[Fact]
    data_sha256: str
    pool_sha256: str


def add_inputs(parser: ArgumentParser) -> None:
    parser.add_argument("--data", required=True, type=Path, help="JSON array of facts")
    parser.add_argument("--candidate-pool", type=Path, help="Control facts (defaults to --data)")
    parser.add_argument("--protocol", type=Path, help="Optional JSON experiment protocol")


def read_facts(data: str | bytes) -> list[Fact]:
    rows = json.loads(data)
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array of facts")

    seen = _RESERVED_IDS.copy()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each fact must be an object")

        name = row.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"Invalid fact ID: {name!r}")

        if name.casefold() in seen:
            raise ValueError(f"Duplicate or reserved fact ID: {name}")
        seen.add(name.casefold())

        prompts = row.get("prompts")
        if (
            not isinstance(prompts, list)
            or len(prompts) != len(PROMPT_TESTS)
            or not all(
                isinstance(text, str) and text.strip()
                for text in (*prompts, row.get("answer"), row.get("relation"))
            )
        ):
            raise ValueError(f"{name}: expected an answer, a relation and three prompts")

        if len({p.strip() for p in prompts}) != len(prompts):
            raise ValueError(f"{name}: expected three distinct prompts")

    return rows


def check_output_paths(args: RunConfig, rows: list[Fact]) -> None:
    out = args.out
    if not out.exists():
        return

    names = {f"{key}.json" for key in _RESERVED_IDS}
    names.add("environment_history.jsonl")
    names.update(row["id"] + ".json" for row in rows)

    inputs = [p for p in (args.data, args.candidate_pool, args.protocol) if p]
    for name in names:
        output = out / name
        if output.exists() and any(output.samefile(p) for p in inputs):
            raise ValueError(f"Output would overwrite an input: {output}")


def load_inputs(args: RunConfig) -> Inputs:
    protocol = json.loads(args.protocol.read_text()) if args.protocol else DEFAULT_PROTOCOL
    validate_protocol(protocol)

    data = args.data.read_bytes()
    rows = read_facts(data)
    if not rows:
        raise ValueError("The dataset must contain at least one fact")

    data_hash = hashlib.sha256(data).hexdigest()
    candidates, pool_hash = rows, data_hash

    if args.candidate_pool:
        pool = args.candidate_pool.read_bytes()
        candidates = read_facts(pool)
        pool_hash = hashlib.sha256(pool).hexdigest()

        facts = {r["id"].casefold(): r for r in rows}

        for control in candidates:
            original = facts.get(control["id"].casefold())

            if original and any(
                original[k] != control[k] for k in ("id", "relation", "answer", "prompts")
            ):
                raise ValueError(f"Conflicting control fact: {control['id']}")

    check_output_paths(args, rows)

    return Inputs(protocol, rows, candidates, data_hash, pool_hash)


def select_controls(rows: list[Fact], pool: list[Fact]) -> dict[str, list[Fact]]:
    control_by_id = {}

    for row in rows:
        same, other = [], []

        for candidate in pool:
            if candidate["id"] == row["id"]:
                continue

            if candidate["relation"] == row["relation"]:
                if not same:
                    same.append(candidate)
            elif len(other) < _OTHER_RELATION_CONTROLS:
                other.append(candidate)

            if same and len(other) == _OTHER_RELATION_CONTROLS:
                break

        control_by_id[row["id"]] = same + other

    return control_by_id
