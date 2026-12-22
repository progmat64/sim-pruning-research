from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .artifacts import read_json, save_refinement, vectors_match
from .attribution.refinement import measure_refinement
from .config import RunConfig, deadline_guard, run_settings, settings_sha256
from .experiment import model_session
from .inputs import HELDOUT_INDEX, add_inputs, load_inputs, select_controls


def _verify(args: RunConfig) -> None:
    inputs = load_inputs(args)
    folder = args.out
    path = folder / "environment.json"
    saved = json.loads(path.read_text()) if path.exists() else {}

    first_id = inputs.rows[0]["id"]
    selected_ids = saved.get("selected_ids", [first_id])
    fact_id = saved.get("refinement_id", first_id)
    if fact_id is None:
        raise ValueError("No selected fact is eligible for IG refinement")

    selected = inputs.rows[: len(selected_ids)]
    if [r["id"] for r in selected] != selected_ids or fact_id not in selected_ids:
        raise ValueError("The selected facts differ from the saved refinement run")
    row = selected[selected_ids.index(fact_id)]

    if saved.get("model", args.model) != args.model or (
        saved.get("data_sha256", inputs.data_sha256) != inputs.data_sha256
    ):
        raise ValueError("The model or dataset differs from the saved results")

    record = json.loads((folder / f"{fact_id}.json").read_text())
    baseline = {r["id"]: r for r in read_json(folder / "baseline.json", [])}[fact_id]

    base_hash = record.get("settings_sha256")
    saved_hash = saved.get("settings_sha256")
    legacy = base_hash is None and saved_hash is None
    reference = record.get("vectors", {}).get("ig", {})

    if legacy and not reference:
        vector_path = folder / f"{fact_id}-ig.npz"
    else:
        digest = reference.get("settings_sha256") if legacy else base_hash
        if not vectors_match(folder, reference, "ig", digest):
            raise ValueError("Missing or corrupt IG vectors")
        vector_path = folder / reference["vectors_file"]

    with np.load(vector_path, allow_pickle=False) as vectors:
        base = vectors["coordinate"]

    config = replace(
        args,
        steps=saved.get("ig_steps", args.steps),
        ig_batch=saved.get("ig_batch") if args.ig_batch is None else args.ig_batch,
        ig_max_nodes=saved.get("ig_max_nodes", args.ig_max_nodes),
        chat=saved.get("chat", False),
    )
    config.validate()
    if not legacy and config.batch_size != saved.get("ig_batch", config.batch_size):
        raise ValueError("The batch size differs from the saved run")

    guard = deadline_guard(inputs.protocol)
    with model_session(config, inputs.protocol, guard) as adapter:
        settings = run_settings(adapter, config, inputs, select_controls(selected, inputs.pool))
        if settings["refinement_id"] != fact_id:
            raise ValueError("The saved refinement fact differs from the first eligible fact")

        if not legacy and not (
            base_hash == saved_hash == baseline.get("settings_sha256") == settings_sha256(settings)
        ):
            raise ValueError("The refinement settings differ from the saved run")

        encoded = [adapter.encode(prompt, config.chat) for prompt in row["prompts"][:HELDOUT_INDEX]]

        result, coordinate, head = measure_refinement(
            adapter,
            encoded,
            [adapter.capture(ids) for ids in encoded],
            baseline["tests"][0]["target"],
            base,
            record["ig_layer_checks"],
            settings=settings,
            guard=guard,
        )

    if legacy:
        result["settings_sha256"] = settings_sha256(dict(settings, legacy_base=True))
    else:
        result["base_vectors_sha256"] = reference["vectors_sha256"]
    result["base_settings_sha256"] = base_hash

    published = save_refinement(folder, result, coordinate, head)
    print(json.dumps(result, indent=2))

    if not published:
        raise SystemExit("IG refinement was not verified. See ig_refinement.json.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, dest="ig_batch")
    add_inputs(p)

    args = RunConfig(**vars(p.parse_args()))

    try:
        _verify(args)
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
