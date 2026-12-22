from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from ..config import MIN_REFINEMENT_NODES, Guard, settings_sha256
from .ig import LayerCheck

if TYPE_CHECKING:
    from ..attention import Adapter, Capture


def _overlaps(x: NDArray, y: NDArray, budgets: Sequence[int]) -> dict[int, float]:
    left = np.argsort(-x.ravel(), kind="stable")
    right = np.argsort(-y.ravel(), kind="stable")
    return {k: len(set(left[:k]).intersection(right[:k])) / k for k in budgets}


def _refined_steps(steps: int) -> int:
    return max(MIN_REFINEMENT_NODES, 2 * steps)


def mean_ig(
    adapter: Adapter,
    ids: Sequence[torch.Tensor],
    captures: Sequence[Capture],
    target: int,
    settings: dict[str, Any],
    *,
    identifier: str | None = None,
    base_nodes: list[list[int]] | None = None,
    guard: Guard | None = None,
) -> tuple[NDArray, list[list[LayerCheck]]]:
    steps = settings["ig_steps"]
    if base_nodes is not None:
        steps = _refined_steps(steps)

    floors = [None] * len(ids) if base_nodes is None else base_nodes
    arrays, checks = [], []
    for i, (prompt, capture, nodes) in enumerate(zip(ids, captures, floors, strict=True)):
        if guard is not None:
            guard()

        scores, diagnostics = adapter.ig(
            prompt,
            capture,
            target,
            steps,
            settings["ig_batch"],
            settings["ig_max_nodes"],
            min_nodes=[2 * n for n in nodes] if nodes is not None else None,
            completeness_tolerance=settings["tolerance"]["ig_completeness_abs"],
        )
        arrays.append(scores)
        checks.append(diagnostics)

        if identifier is not None:
            error = max(abs(c["completeness_error"]) for c in diagnostics)
            print("IG_DONE", adapter.key, identifier, i, "max_completeness", error, flush=True)

    return np.mean(arrays, axis=0), checks


def measure_refinement(
    adapter: Adapter,
    ids: Sequence[torch.Tensor],
    captures: Sequence[Capture],
    target: int,
    base: NDArray,
    base_checks: Sequence[Sequence[LayerCheck]],
    *,
    settings: dict[str, Any],
    guard: Guard | None = None,
) -> tuple[dict[str, Any], NDArray | None, NDArray | None]:
    steps = settings["ig_steps"]
    refined_steps = _refined_steps(steps)
    tolerance = settings["tolerance"]["ig_completeness_abs"]

    result = dict(id=settings["refinement_id"], settings_sha256=settings_sha256(settings))

    base_nodes = [[layer.get("steps", steps) for layer in group] for group in base_checks]
    required = max(refined_steps, max(2 * n for group in base_nodes for n in group))

    if required > settings["ig_max_nodes"]:
        result.update(
            passed=False,
            reason="Independent refinement exceeds ig_max_nodes",
            required_nodes=required,
            max_nodes=settings["ig_max_nodes"],
            base_nodes=base_nodes,
        )
        return result, None, None

    fine, checks = mean_ig(
        adapter, ids, captures, target, settings, base_nodes=base_nodes, guard=guard
    )
    shape = (len(adapter.layers), adapter.heads, adapter.dim)
    base_head, fine_head = base.reshape(shape).sum(-1), fine.reshape(shape).sum(-1)

    budgets = settings["budgets"]
    overlaps = {}
    for unit, x, y in (("coordinate", base, fine), ("head", base_head, fine_head)):
        for k, value in _overlaps(x, y, budgets[unit]).items():
            overlaps[f"{unit}_{k}"] = value

    result.update(
        steps=[steps, refined_steps],
        mode=("mean of two calibration prompts; realized layerwise nodes at least doubled"),
        overlap_by_budget=overlaps,
        coordinate_top50_overlap=overlaps.get("coordinate_50"),
        head_top3_overlap=overlaps.get("head_3"),
        base_nodes=base_nodes,
        refined_nodes=[[layer["steps"] for layer in group] for group in checks],
        max_completeness_refined=max(
            abs(layer["completeness_error"]) for group in checks for layer in group
        ),
        coordinates_converged=all(layer["converged"] for group in checks for layer in group),
    )

    result["passed"] = (
        min(overlaps.values()) >= settings["tolerance"]["ig_topk_overlap_min"]
        and result["max_completeness_refined"] <= tolerance
        and result["coordinates_converged"]
        and all(
            abs(layer["completeness_error"]) <= tolerance and layer.get("converged", True)
            for group in base_checks
            for layer in group
        )
    )

    return result, fine, fine_head
