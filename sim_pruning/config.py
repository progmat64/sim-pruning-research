from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from sys import float_info
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .attention import Adapter
    from .inputs import Fact, Inputs


Guard = Callable[[], None]

DEFAULT_IG_STEPS = 20
DEFAULT_IG_BATCH = 5
DEFAULT_CUDA_BATCH = 21
DEFAULT_IG_MAX_NODES = 10240
DEFAULT_PATH_POWER = 4
DEFAULT_COMPLETENESS_TOLERANCE = 0.005
DEFAULT_OVERLAP = 0.8
DEFAULT_NLA_K = 50
MIN_REFINEMENT_NODES = 40
_DEADLINE_MARGIN_SECONDS = 180


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    model: str
    data: Path
    out: Path
    device: str = "cpu"
    candidate_pool: Path | None = None
    protocol: Path | None = None
    max_facts: int = 20
    chat: bool = False
    online: bool = False
    baseline_only: bool = False

    ig_batch: int | None = None
    steps: int = DEFAULT_IG_STEPS
    ig_max_nodes: int = DEFAULT_IG_MAX_NODES

    @property
    def batch_size(self) -> int:
        if self.ig_batch is not None:
            return self.ig_batch

        return DEFAULT_CUDA_BATCH if self.device.split(":")[0] == "cuda" else DEFAULT_IG_BATCH

    def validate(self) -> None:
        if self.max_facts < 1:
            raise ValueError("--max-facts must be positive")

        if not 1 <= self.steps <= self.ig_max_nodes or self.batch_size < 1:
            raise ValueError("Require 1 <= --steps <= --ig-max-nodes and positive batch")

        minimum = max(MIN_REFINEMENT_NODES, 4 * self.steps)
        if not self.baseline_only and self.ig_max_nodes < minimum:
            raise ValueError(f"Independent refinement requires --ig-max-nodes >= {minimum}")


DEFAULT_PROTOCOL: dict[str, Any] = {
    "seed": 20261116,
    "random_seeds": [42, 43, 44],
    "budgets": {"head": [1, 3], "coordinate": [10, 50]},
    "tolerance": {
        "ig_completeness_abs": DEFAULT_COMPLETENESS_TOLERANCE,
        "ig_topk_overlap_min": DEFAULT_OVERLAP,
        "identity_atol_fp32": 2e-5,
        "reconstruction_rtol_fp32": 1e-4,
        "nla_direct_atol_fp32": 2e-4,
    },
}


def deadline_guard(protocol: dict[str, Any]) -> Guard:
    deadline = protocol.get("deadline_utc")
    cutoff = None
    if deadline:
        instant = datetime.fromisoformat(deadline)
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=UTC)
        cutoff = instant.timestamp() - _DEADLINE_MARGIN_SECONDS

    def guard() -> None:
        if cutoff is not None and time.time() >= cutoff:
            raise TimeoutError("Research deadline reached")

    return guard


def validate_protocol(protocol: dict) -> None:
    if not isinstance(protocol, dict):
        raise ValueError("Expected a JSON object for the experiment protocol")

    seed = protocol.get("seed")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the PyTorch seed range")

    seeds = protocol.get("random_seeds")
    if not isinstance(seeds, list) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("random_seeds must be a list of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate random seed")

    tolerance = protocol.get("tolerance")
    if not isinstance(tolerance, dict):
        raise ValueError("Expected a tolerance object")

    for name in DEFAULT_PROTOCOL["tolerance"]:
        value = tolerance.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= float_info.max
        ):
            raise ValueError(f"tolerance.{name} must be a finite nonnegative number")

    if tolerance["ig_topk_overlap_min"] > 1:
        raise ValueError("tolerance.ig_topk_overlap_min cannot exceed 1")

    budgets = protocol.get("budgets")
    if not isinstance(budgets, dict) or set(budgets) != {"coordinate", "head"}:
        raise ValueError("Expected head and coordinate budgets")

    for unit, sizes in budgets.items():
        if (
            not isinstance(sizes, list)
            or not sizes
            or any(type(k) is not int or k < 1 for k in sizes)
        ):
            raise ValueError(f"{unit} budgets must be positive integers")

        if len(set(sizes)) != len(sizes):
            raise ValueError(f"Duplicate {unit} budget")


def check_capacity(budgets: dict[str, list[int]], adapter: Adapter) -> None:
    for unit, width in (("head", adapter.heads), ("coordinate", adapter.channels)):
        limit = len(adapter.layers) * width
        if max(budgets[unit]) > limit:
            raise ValueError(f"{unit} budget exceeds model capacity ({limit})")


def run_settings(
    adapter: Adapter, config: RunConfig, inputs: Inputs, controls: dict[str, list[Fact]]
) -> dict[str, Any]:
    import torch
    import transformers

    protocol = inputs.protocol
    selected = inputs.rows[: len(controls)]
    refinement_id = next((r["id"] for r in selected if adapter.accepted(r["answer"])), None)

    root = Path(__file__).resolve().parent
    code = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if p.name not in {"validate_refinement.py", "admit_models.py"}
    )

    return dict(
        model=config.model,
        path=adapter.path,
        repository=adapter.repository,
        revision=adapter.revision,
        python=platform.python_version(),
        numpy=version("numpy"),
        scipy=version("scipy"),
        tokenizers=version("tokenizers"),
        device=str(adapter.device),
        dtype=str(adapter.dtype),
        torch=torch.__version__,
        transformers=transformers.__version__,
        heads=adapter.heads,
        head_dim=adapter.dim,
        layers=len(adapter.layers),
        cuda_gpu=torch.cuda.get_device_name(adapter.device)
        if str(adapter.device).startswith("cuda")
        else None,
        chat=config.chat,
        code_sha256={path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in code},
        data_sha256=inputs.data_sha256,
        candidate_pool_sha256=inputs.pool_sha256,
        ig_steps=config.steps,
        ig_batch=config.batch_size,
        ig_max_nodes=config.ig_max_nodes,
        selected_ids=list(controls),
        control_ids={key: [r["id"] for r in group] for key, group in controls.items()},
        refinement_id=refinement_id,
        budgets=protocol["budgets"],
        tolerance=protocol["tolerance"],
        seed=protocol["seed"],
        random_seeds=protocol["random_seeds"],
    )


def settings_sha256(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
