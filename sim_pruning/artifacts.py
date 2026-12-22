from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from contextlib import contextmanager
from itertools import product
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from .inputs import HELDOUT_INDEX, PROMPT_TESTS

_PROBABILITY_EPS = 1e-6
_T = TypeVar("_T", dict, list)


def read_json(path: Path, default: _T) -> _T:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return default

    return value if isinstance(value, type(default)) else default


def matches_settings(record: dict[str, Any], settings_hash: str | None) -> bool:
    return bool(settings_hash) and record.get("settings_sha256") == settings_hash


@contextmanager
def _atomic_path(path: Path) -> Generator[Path, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_vectors(
    folder: Path, prefix: str, settings_hash: str, coordinate: NDArray, head: NDArray
) -> dict[str, str]:
    filename = f"{prefix}-{settings_hash}-{uuid4().hex}.npz"

    with _atomic_path(folder / filename) as temp:
        np.savez_compressed(temp, coordinate=coordinate, head=head)
        digest = _file_hash(temp)

    return {
        "vectors_file": filename,
        "vectors_sha256": digest,
        "settings_sha256": settings_hash,
    }


def vectors_match(
    folder: Path,
    reference: dict[str, str] | None,
    prefix: str,
    settings_hash: str | None,
) -> bool:
    if not isinstance(reference, dict):
        return False

    name = reference.get("vectors_file")
    if not (
        settings_hash
        and reference.get("settings_sha256") == settings_hash
        and isinstance(name, str)
        and Path(name).name == name
        and name.startswith(f"{prefix}-{settings_hash}-")
        and name.endswith(".npz")
    ):
        return False

    try:
        digest = _file_hash(folder / name)
    except (OSError, ValueError):
        return False

    return digest == reference.get("vectors_sha256")


def _probabilities_valid(metrics) -> bool:
    if not isinstance(metrics, dict):
        return False

    target = metrics.get("p")
    accepted = metrics.get("accepted_p")
    return (
        isinstance(target, (int, float))
        and not isinstance(target, bool)
        and isinstance(accepted, (int, float))
        and not isinstance(accepted, bool)
        and 0 <= target <= 1
        and target <= accepted <= 1 + _PROBABILITY_EPS
    )


def baseline_valid(record: dict, settings_hash: str | None) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("id"), str):
        return False
    if not matches_settings(record, settings_hash):
        return False

    if "excluded" in record:
        return record["excluded"] == "no accepted single-token spelling" and "tests" not in record

    tests = record.get("tests")
    if not isinstance(tests, list) or len(tests) != len(PROMPT_TESTS):
        return False

    for variant, test in enumerate(tests):
        if not _probabilities_valid(test) or test.get("variant") != variant:
            return False

        target = test.get("target")
        accepted = test.get("accepted")
        if not isinstance(accepted, list) or any(type(t) is not int or t < 0 for t in accepted):
            return False
        if type(target) is not int or target not in accepted or target != tests[0]["target"]:
            return False
        if not isinstance(test.get("correct"), bool):
            return False

    return True


def _mask_key(item):
    return item["unit"], item["budget"], item["method"], item["seed"]


def _measurement_consistent(item, baseline) -> bool:
    before, after = item["before"], item["after"]
    expected = baseline[item["test"]]["tests"][item["variant"]]

    return (
        before == expected
        and _probabilities_valid(after)
        and isclose(item["delta_pp"], 100 * (before["p"] - after["p"]))
        and isclose(item["accepted_delta_pp"], 100 * (before["accepted_p"] - after["accepted_p"]))
    )


def _ablations_complete(record, settings, baseline) -> bool:
    try:
        masks = record["masks"]
        results = record["measurements"]
        owner = record["id"]
        selected = settings["control_ids"][owner]
        controls = [key for key in selected if "excluded" not in baseline[key]]
        if record["selected_control_ids"] != selected or record["control_ids"] != controls:
            return False

        expected = {
            (unit, size, method if seed is None else method + "_random", seed)
            for unit, sizes in settings["budgets"].items()
            for size in sizes
            for method in ("ig", "nla")
            for seed in (None, *settings["random_seeds"])
        }
        if not expected or len(masks) != len(expected) or {_mask_key(m) for m in masks} != expected:
            return False

        channel_count = settings["heads"] * settings["head_dim"]
        for mask in masks:
            width = settings["head_dim"] if mask["unit"] == "head" else 1
            channels = mask["channels"]
            valid = {
                (layer, index)
                for layer, index in channels
                if type(layer) is int
                and 0 <= layer < settings["layers"]
                and type(index) is int
                and 0 <= index < channel_count
            }
            if len(valid) != len(channels) or len(valid) != mask["budget"] * width:
                return False
            # A head mask must cover whole heads, including for random controls.
            components = {(layer, index // width) for layer, index in valid}
            if len(components) != mask["budget"]:
                return False
            if mask["seed"] is None:
                declared = mask["components"]
                if len(declared) != len(components) or set(map(tuple, declared)) != components:
                    return False

        queries = {(owner, index, role) for index, role in PROMPT_TESTS}
        queries.update((control, HELDOUT_INDEX, "control") for control in controls)

        missing = set(product(expected, queries))
        for item in results:
            if item["owner"] != owner or not _measurement_consistent(item, baseline):
                return False
            missing.remove((_mask_key(item), (item["test"], item["variant"], item["role"])))

        return not missing
    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False


def measurement_valid(
    folder: Path,
    record: dict[str, Any],
    fact_id: str,
    settings: dict,
    baseline: dict,
) -> bool:
    settings_hash = baseline[fact_id]["settings_sha256"]
    vectors = record.get("vectors")

    return (
        matches_settings(record, settings_hash)
        and record.get("id") == fact_id
        and record.get("status") == "complete"
        and isinstance(record.get("checks"), dict)
        and record["checks"].get("ig_valid") is True
        and _ablations_complete(record, settings, baseline)
        and isinstance(vectors, dict)
        and all(
            vectors_match(folder, vectors.get(key), key, settings_hash) for key in ("nla", "ig")
        )
    )


def refinement_matches(folder: Path, result: dict, settings: dict, base: dict) -> bool:
    digest = base.get("settings_sha256")
    reference = base["vectors"]["ig"]
    overlaps = result.get("overlap_by_budget")
    threshold = settings["tolerance"]["ig_topk_overlap_min"]

    def valid_overlap(value) -> bool:
        return type(value) in (int, float) and threshold <= value <= 1

    return (
        matches_settings(result, digest)
        and result.get("passed") is True
        and result.get("id") == settings["refinement_id"] == base.get("id")
        and result.get("base_vectors_sha256") == reference["vectors_sha256"]
        and isinstance(overlaps, dict)
        and all(
            valid_overlap(overlaps.get(f"{unit}_{k}"))
            for unit, sizes in settings["budgets"].items()
            for k in sizes
        )
        and vectors_match(folder, result, "ig_refinement_vectors", digest)
    )


def dump(path: str | Path, obj: object) -> None:
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    with _atomic_path(Path(path)) as temp:
        temp.write_text(payload + "\n", encoding="utf-8")


def save_refinement(
    folder: Path,
    result: dict[str, Any],
    coordinate: NDArray | None,
    head: NDArray | None,
    *,
    replace_incompatible: bool = False,
) -> bool:
    verified = folder / "ig_refinement_verified.json"
    previous = read_json(verified, {})
    same_run = matches_settings(previous, result["settings_sha256"])

    if same_run and previous.get("id") == result["id"] and not result["passed"]:
        verified.unlink(missing_ok=True)

    dump(folder / "ig_refinement.json", result)
    if not result["passed"] or coordinate is None or head is None:
        return False
    if previous.get("settings_sha256") and not same_run and not replace_incompatible:
        return False

    if previous and "overlap_by_budget" not in previous:
        archive = folder / "ig_refinement_max_budget_only.json"
        if not archive.exists():
            dump(archive, previous)

    reference = save_vectors(
        folder, "ig_refinement_vectors", result["settings_sha256"], coordinate, head
    )
    dump(verified, dict(result, **reference))

    return True
