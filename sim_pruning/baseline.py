from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from .artifacts import baseline_valid, dump, read_json
from .attention import Adapter
from .inputs import HELDOUT_INDEX, Fact

Encode = Callable[[str], torch.Tensor]


def _predict(adapter: Adapter, row: Fact, encode: Encode, settings_hash: str) -> dict:
    accepted = adapter.accepted(row["answer"])
    meta = dict(id=row["id"], settings_sha256=settings_hash)

    if not accepted:
        return dict(**meta, excluded="no accepted single-token spelling")

    target = None
    tests = []
    for variant, prompt in enumerate(row["prompts"]):
        ids = encode(prompt)
        with torch.no_grad():
            logits = adapter.forward(ids).logits[0, -1].float()

        if target is None:
            target = max(accepted, key=lambda t, z=logits: float(z[t]))

        tests.append(
            dict(
                variant=variant,
                prompt=prompt,
                target=target,
                accepted=accepted,
                **adapter.metrics(logits, target, accepted),
            )
        )

    return dict(
        **meta,
        answer=row["answer"],
        relation=row["relation"],
        tests=tests,
        calibration_correct=all(t["correct"] for t in tests[:HELDOUT_INDEX]),
        heldout_correct=tests[HELDOUT_INDEX]["correct"],
    )


def measure_baseline(
    adapter: Adapter,
    rows: list[Fact],
    controls: dict[str, list[Fact]],
    out: Path,
    settings_hash: str,
    *,
    encode: Encode,
) -> dict[str, dict[str, Any]]:
    unique = {row["id"]: row for row in rows}

    for group in controls.values():
        for control in group:
            unique.setdefault(control["id"], control)

    path = out / "baseline.json"
    cache = {
        r["id"]: r
        for r in read_json(path, [])
        if baseline_valid(r, settings_hash) and r["id"] in unique
    }

    for identifier, row in unique.items():
        if adapter.guard is not None:
            adapter.guard()

        if identifier in cache:
            continue

        record = _predict(adapter, row, encode, settings_hash)
        cache[identifier] = record
        dump(path, list(cache.values()))

        if "tests" in record:
            correct = [t["correct"] for t in record["tests"]]
            print("BASELINE", adapter.key, identifier, correct, flush=True)

    return cache
