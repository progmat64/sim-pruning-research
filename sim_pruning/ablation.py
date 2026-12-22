from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from .attention import Adapter
from .baseline import Encode
from .inputs import HELDOUT_INDEX, PROMPT_TESTS, Fact

Unit = Literal["head", "coordinate"]
Scores = dict[str, dict[str, NDArray]]
Record = dict[str, Any]


def _top_components(scores: NDArray, count: int) -> list[list[int]]:
    order = np.argsort(-scores.ravel(), kind="stable")[:count]
    return np.column_stack(np.unravel_index(order, scores.shape)).tolist()


def _channels(components, unit: Unit, dim: int) -> list[list[int]]:
    if unit == "coordinate":
        return components
    return [[layer, head * dim + offset] for layer, head in components for offset in range(dim)]


def _random_components(components, width: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    counts = Counter(layer for layer, _ in components)

    return [
        [layer, int(index)]
        for layer, count in sorted(counts.items())
        for index in rng.choice(width, count, replace=False)
    ]


def _masks(adapter: Adapter, scores: Scores, settings, ig_valid: bool) -> Iterator[Record]:
    for unit, budgets in settings["budgets"].items():
        width = adapter.heads if unit == "head" else adapter.channels
        rankings = {
            method: _top_components(arrays[unit], max(budgets))
            for method, arrays in scores.items()
            if method != "ig" or ig_valid
        }

        for budget in budgets:
            for method, ranked in rankings.items():
                top = ranked[:budget]
                for seed in (None, *settings["random_seeds"]):
                    chosen = top if seed is None else _random_components(top, width, seed)
                    yield dict(
                        unit=unit,
                        budget=budget,
                        method=method if seed is None else method + "_random",
                        seed=seed,
                        components=top if seed is None else None,
                        channels=_channels(chosen, unit, adapter.dim),
                    )


def run_ablations(
    adapter: Adapter,
    row: Fact,
    controls: list[Fact],
    baseline: dict[str, Record],
    scores: Scores,
    settings: Record,
    *,
    ig_valid: bool,
    encode: Encode,
) -> tuple[list[Record], list[Record], Record]:
    initial_count = adapter.mask_validation_count
    heldout = encode(row["prompts"][HELDOUT_INDEX])
    with torch.no_grad():
        reference = adapter.forward(heldout).logits[0, -1].detach().clone()

    with torch.no_grad(), adapter.intervention(mask=[]):
        identity = adapter.forward(heldout).logits[0, -1]
    checks = {"identity_error": float((reference - identity).abs().max())}

    tests = [(row, index, role) for index, role in PROMPT_TESTS]
    tests.extend((control, HELDOUT_INDEX, "control") for control in controls)

    queries = []
    for fact, variant, role in tests:
        record = baseline[fact["id"]]
        if "excluded" in record:
            continue

        before = record["tests"][variant]
        ids = encode(fact["prompts"][variant])
        queries.append((fact["id"], variant, role, ids, before))

    masks, measurements = [], []
    for mask in _masks(adapter, scores, settings, ig_valid):
        masks.append(mask)

        for identifier, variant, role, ids, before in queries:
            after = adapter.measure(ids, before["target"], before["accepted"], mask["channels"])
            measurements.append(
                dict(
                    owner=row["id"],
                    test=identifier,
                    variant=variant,
                    role=role,
                    unit=mask["unit"],
                    budget=mask["budget"],
                    method=mask["method"],
                    seed=mask["seed"],
                    before=before,
                    after=after,
                    delta_pp=100 * (before["p"] - after["p"]),
                    accepted_delta_pp=100 * (before["accepted_p"] - after["accepted_p"]),
                )
            )

    with torch.no_grad():
        restored = adapter.forward(heldout).logits[0, -1]

    checks["restoration_error"] = float((reference - restored).abs().max())
    checks["remaining_hooks"] = adapter.hooks()
    checks["mask_validation_count"] = adapter.mask_validation_count - initial_count

    limit = settings["tolerance"]["identity_atol_fp32"]
    if (
        checks["identity_error"] > limit
        or checks["restoration_error"] > limit
        or checks["remaining_hooks"]
    ):
        raise RuntimeError("Intervention isolation failure")

    return masks, measurements, checks
