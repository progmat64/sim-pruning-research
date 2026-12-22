from __future__ import annotations

import gc
import json
import resource
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import torch

from .ablation import Scores, run_ablations
from .artifacts import (
    dump,
    measurement_valid,
    read_json,
    refinement_matches,
    save_refinement,
    save_vectors,
)
from .attention import Adapter
from .attribution.refinement import mean_ig, measure_refinement
from .baseline import Encode, measure_baseline
from .config import (
    Guard,
    RunConfig,
    check_capacity,
    deadline_guard,
    run_settings,
    settings_sha256,
)
from .inputs import HELDOUT_INDEX, Fact, load_inputs, select_controls

Record = dict[str, Any]
_CPU_THREADS = 4
_PROMPT_CACHE_SIZE = 256


@contextmanager
def model_session(
    config: RunConfig, protocol: Record, guard: Guard
) -> Generator[Adapter, None, None]:
    guard()
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    devices = [] if device.type == "cpu" else [device]
    threads = torch.get_num_threads()
    seed = protocol["seed"]

    with (
        torch.cuda.device(device) if cuda else nullcontext(),
        torch.random.fork_rng(devices=devices, device_type=device.type),
    ):
        tf32 = torch.backends.cuda.matmul.allow_tf32 if cuda else None
        try:
            torch.set_num_threads(_CPU_THREADS)
            torch.default_generator.manual_seed(seed)
            if cuda:
                torch.cuda.manual_seed(seed)
                torch.backends.cuda.matmul.allow_tf32 = False
            elif device.type == "mps":
                torch.mps.manual_seed(seed)

            adapter = Adapter(
                config.model, config.device, dtype=torch.float32, local_only=not config.online
            )
            adapter.guard = guard

            guard()
            check_capacity(protocol["budgets"], adapter)

            yield adapter
        finally:
            torch.set_num_threads(threads)
            if tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = tf32


def _save_environment(out: Path, settings, digest: str) -> None:
    path = out / "environment.json"

    if path.exists():
        with (out / "environment_history.jsonl").open("a") as history:
            history.write(json.dumps(json.loads(path.read_text())) + "\n")

    dump(path, dict(settings, settings_sha256=digest, started_utc=datetime.now(UTC).isoformat()))


def _peak_memory(device: str) -> Record:
    return dict(
        cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.startswith("cuda")
        else None,
        process_max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rss_unit="bytes" if sys.platform == "darwin" else "KiB",
    )


@dataclass
class _Experiment:
    adapter: Adapter
    out: Path
    settings: Record
    digest: str
    guard: Guard
    baseline: dict[str, Record]
    encode: Encode
    refined: bool = False

    def _attribute(self, row: Fact) -> tuple[Scores, Record]:
        identifier = row["id"]
        target = self.baseline[identifier]["tests"][0]["target"]

        ids = [self.encode(p) for p in row["prompts"][:HELDOUT_INDEX]]
        captures = [self.adapter.capture(x) for x in ids]

        recon = max(c["reconstruction_relative_error"] for c in captures)
        tolerance = self.settings["tolerance"]
        limit = tolerance["reconstruction_rtol_fp32"]

        if recon > limit:
            return {}, dict(
                status="rejected", reason="attention reconstruction", error=recon, limit=limit
            )

        phase = time.monotonic()
        nla, nla_heads, nla_check = self.adapter.nla_pair(
            captures, [target, target], k=max(self.settings["budgets"]["coordinate"])
        )
        nla_seconds = time.monotonic() - phase
        print("NLA_DONE", self.adapter.key, identifier, nla_check, flush=True)

        if nla_check["direct_logit_error"] > tolerance["nla_direct_atol_fp32"]:
            return {}, dict(status="rejected", reason="NLA direct agreement", checks=nla_check)

        phase = time.monotonic()
        coords, layers = mean_ig(
            self.adapter, ids, captures, target, self.settings, identifier=identifier
        )
        ig_seconds = time.monotonic() - phase

        converged = all(c["converged"] for group in layers for c in group)
        error = max(abs(c["completeness_error"]) for group in layers for c in group)

        shape = (len(self.adapter.layers), self.adapter.heads, self.adapter.dim)
        scores = {
            "nla": dict(coordinate=nla, head=nla_heads),
            "ig": dict(coordinate=coords, head=coords.reshape(shape).sum(-1)),
        }
        self.guard()
        vectors = {
            method: save_vectors(self.out, method, self.digest, **arrays)
            for method, arrays in scores.items()
        }

        refinement = None
        refinement_seconds = 0.0
        if identifier == self.settings["refinement_id"] and converged:
            phase = time.monotonic()
            refinement, fine, fine_heads = measure_refinement(
                self.adapter,
                ids,
                captures,
                target,
                coords,
                layers,
                settings=self.settings,
                guard=self.guard,
            )
            refinement["base_vectors_sha256"] = vectors["ig"]["vectors_sha256"]
            self.refined = save_refinement(
                self.out, refinement, fine, fine_heads, replace_incompatible=True
            )
            refinement_seconds = time.monotonic() - phase

        valid = converged and error <= tolerance["ig_completeness_abs"] and self.refined

        return scores, dict(
            vectors=vectors,
            status="complete" if valid else "nla_complete_ig_rejected",
            timings=dict(
                nla_seconds=nla_seconds,
                ig_seconds=ig_seconds,
                independent_refinement_seconds=refinement_seconds,
            ),
            checks=dict(
                reconstruction_relative_error=recon,
                reconstruction_details=[cap.get("reconstruction_details", {}) for cap in captures],
                nla=nla_check,
                ig_max_completeness=error,
                ig_coordinates_converged=converged,
                ig_valid=valid,
                refinement=refinement,
                refinement_valid=self.refined,
            ),
            ig_layer_checks=layers,
        )

    def _measure(self, row: Fact, controls: list[Fact]) -> Record:
        started = time.monotonic()
        scores, record = self._attribute(row)
        if record["status"] == "rejected":
            return record

        measured = [r for r in controls if "excluded" not in self.baseline[r["id"]]]
        phase = time.monotonic()
        masks, measurements, isolation = run_ablations(
            self.adapter,
            row,
            measured,
            self.baseline,
            scores,
            self.settings,
            ig_valid=record["checks"]["ig_valid"],
            encode=self.encode,
        )

        self.guard()
        record["checks"].update(isolation)
        record["timings"]["interventions_seconds"] = time.monotonic() - phase

        return dict(
            **record,
            answer=row["answer"],
            relation=row["relation"],
            selected_control_ids=[r["id"] for r in controls],
            control_ids=[r["id"] for r in measured],
            control_relations=[r["relation"] for r in measured],
            peak_memory=_peak_memory(self.settings["device"]),
            masks=masks,
            measurements=measurements,
            seconds=time.monotonic() - started,
        )

    def process(self, row: Fact, controls: list[Fact]) -> str:
        self.guard()
        identifier = row["id"]
        if "excluded" in self.baseline[identifier]:
            return "excluded"

        dest = self.out / f"{identifier}.json"
        previous = read_json(dest, {})

        if (
            previous.get("settings_sha256") == self.digest
            and previous.get("id") == identifier
            and previous.get("status") == "rejected"
        ):
            return "rejected"

        if measurement_valid(self.out, previous, identifier, self.settings, self.baseline):
            if identifier == self.settings["refinement_id"]:
                proof = read_json(self.out / "ig_refinement_verified.json", {})
                self.refined = refinement_matches(self.out, proof, self.settings, previous)
            if self.refined:
                return "complete"

        record = self._measure(row, controls)
        dump(dest, dict(id=identifier, settings_sha256=self.digest, **record))

        if record["status"] != "rejected":
            elapsed = round(record["seconds"], 1)
            print("FACT_DONE", self.adapter.key, identifier, elapsed, "seconds", flush=True)

        gc.collect()
        if self.settings["device"] == "mps":
            torch.mps.empty_cache()
        if self.settings["device"].startswith("cuda"):
            torch.cuda.empty_cache()

        return record["status"]


def _run_facts(
    experiment: _Experiment,
    rows: list[Fact],
    controls: dict[str, list[Fact]],
    started: float,
) -> None:
    groups = {"completed": [], "excluded": [], "rejected": []}
    progress: Record = dict(settings_sha256=experiment.digest, total=len(rows), **groups)

    for row in rows:
        identifier = row["id"]
        status = experiment.process(row, controls[identifier])

        group = {
            "complete": "completed",
            "excluded": "excluded",
            "rejected": "rejected",
            "nla_complete_ig_rejected": "rejected",
        }[status]
        groups[group].append(identifier)

        progress["seconds"] = time.monotonic() - started
        dump(experiment.out / "progress.json", progress)

    progress.update(seconds=time.monotonic() - started, finished_utc=datetime.now(UTC).isoformat())
    dump(experiment.out / "finished.json", progress)


def run_experiment(config: RunConfig) -> None:
    config.validate()
    inputs = load_inputs(config)
    guard = deadline_guard(inputs.protocol)

    started = time.monotonic()
    rows = inputs.rows[: config.max_facts]
    controls = select_controls(rows, inputs.pool)

    with model_session(config, inputs.protocol, guard) as adapter:
        settings = run_settings(adapter, config, inputs, controls)
        digest = settings_sha256(settings)
        _save_environment(config.out, settings, digest)

        encode = lru_cache(maxsize=_PROMPT_CACHE_SIZE)(partial(adapter.encode, chat=config.chat))
        baseline = measure_baseline(adapter, rows, controls, config.out, digest, encode=encode)

        if not config.baseline_only:
            experiment = _Experiment(adapter, config.out, settings, digest, guard, baseline, encode)
            _run_facts(experiment, rows, controls, started)
