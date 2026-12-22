from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from math import isfinite
from numbers import Integral
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray

from .. import config
from ..config import Guard

if TYPE_CHECKING:
    from ..attention import Adapter, Capture

DEFAULT_COMPLETENESS_TOLERANCE = config.DEFAULT_COMPLETENESS_TOLERANCE
_QUADRATURE_CACHE_SIZE = 16
_FALLBACK_SPLIT = 0.75
_NUMPY_QUADRATURE_MAX_NODES = 640
_COORDINATE_TOLERANCE = 1e-4


class LayerCheck(TypedDict):
    layer: int
    steps: int
    quadrature: str
    zero_p: float
    endpoint_p: float
    sum: float
    completeness_error: float
    previous_steps: int | None
    max_coordinate_change: float | None
    max_split_coordinate_change: float | None
    split_completeness_error: float | None
    coordinate_tolerance: float
    converged: bool


ProbabilityFn = Callable[[torch.Tensor], torch.Tensor]
LayerProgress = Callable[[int, LayerCheck], None]
IGResult = tuple[NDArray[np.float32], list[LayerCheck]]


@lru_cache(maxsize=_QUADRATURE_CACHE_SIZE)
def _cached_quadrature_nodes(count: int) -> tuple[NDArray, NDArray]:
    if count > _NUMPY_QUADRATURE_MAX_NODES:
        from scipy.special import roots_legendre

        return roots_legendre(count)
    return np.polynomial.legendre.leggauss(count)


def quadrature_nodes(count: int) -> tuple[NDArray, NDArray]:
    nodes, weights = _cached_quadrature_nodes(count)
    return nodes.copy(), weights.copy()


@torch.enable_grad()
def _integrate_layer(
    probability: ProbabilityFn,
    z: torch.Tensor,
    node_count: int,
    batch_size: int,
    path_power: float,
    device: torch.device,
    *,
    split_at: float | None = None,
) -> torch.Tensor:
    if split_at is not None:
        left_nodes, left_weights = _cached_quadrature_nodes(node_count // 2)
        right_nodes, right_weights = _cached_quadrature_nodes(node_count - node_count // 2)

        left_scale, right_scale = split_at / 2, (1 - split_at) / 2
        unit_nodes = np.concatenate(
            ((left_nodes + 1) * left_scale, split_at + (right_nodes + 1) * right_scale)
        )
        unit_weights = np.concatenate((left_weights * left_scale, right_weights * right_scale))
    else:
        nodes, weights = _cached_quadrature_nodes(node_count)
        unit_nodes, unit_weights = (nodes + 1) / 2, weights / 2

    # The substitution alpha = t**path_power concentrates nodes near the zero baseline.
    alphas = torch.as_tensor(unit_nodes**path_power, device=device, dtype=torch.float32)
    quadrature = torch.as_tensor(
        unit_weights * path_power * unit_nodes ** (path_power - 1),
        device=device,
        dtype=torch.float32,
    )

    z_float = z.float()
    gradient_integral = torch.zeros_like(z_float)

    for start in range(0, node_count, batch_size):
        stop = start + batch_size
        alpha = alphas[start:stop]
        scaled = (alpha[:, None] * z_float).detach().requires_grad_(True)

        gradient = torch.autograd.grad(probability(scaled).sum(), scaled)[0].float()
        gradient_integral += (gradient * quadrature[start:stop, None]).sum(0)

    return z_float * gradient_integral


def _validate_inputs(
    ids: torch.Tensor,
    capture: Capture,
    target: int,
    *,
    steps: int,
    batch: int,
    max_nodes: int,
    min_nodes: Sequence[int] | None,
    path_power: float,
    completeness_tolerance: float,
):

    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("ids must contain one nonempty prompt in a 2D tensor")

    if isinstance(target, bool) or not isinstance(target, Integral) or target < 0:
        raise ValueError("target must be a nonnegative token ID")

    if torch.is_inference_mode_enabled():
        raise RuntimeError("IG must run outside torch.inference_mode()")

    for name, value in (
        ("steps", steps),
        ("batch", batch),
        ("max_nodes", max_nodes),
    ):
        if not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    if not isfinite(path_power) or path_power <= 0:
        raise ValueError("path_power must be finite and positive")

    if not isfinite(completeness_tolerance) or completeness_tolerance < 0:
        raise ValueError("completeness_tolerance must be finite and nonnegative")

    states = capture["states"]
    if len(states) == 0:
        raise ValueError("capture must contain at least one layer")

    starting_floors = () if min_nodes is None else tuple(min_nodes)
    if starting_floors and (
        len(starting_floors) != len(states)
        or any(not isinstance(n, Integral) or n <= 0 for n in starting_floors)
    ):
        raise ValueError("min_nodes must contain one positive integer per layer")

    if steps > max_nodes or any(n > max_nodes for n in starting_floors):
        raise ValueError("steps and min_nodes cannot exceed max_nodes")

    return states, starting_floors or (steps,) * len(states)


@torch.no_grad()
def _endpoints(
    probability: ProbabilityFn,
    z: torch.Tensor,
    batch: int,
    layer: int,
) -> tuple[float, float]:
    endpoints = torch.stack([torch.zeros_like(z), z])
    values = torch.cat([probability(chunk) for chunk in endpoints.split(batch)])

    if not torch.isfinite(values).all():
        raise RuntimeError(f"Nonfinite IG endpoint at layer {layer}")

    zero, endpoint = values.tolist()
    return zero, endpoint


def _split_diagnostics(
    score: torch.Tensor,
    splits: tuple[torch.Tensor, ...],
    previous_splits: tuple[torch.Tensor, ...],
    delta: float,
    layer: int,
) -> tuple[float, float]:
    # Coordinate errors can cancel in the sum even when the ranking is unstable.
    errors = [float(s.sum()) - delta for s in splits]
    changes = [float((score - s).abs().max()) for s in splits + previous_splits]
    if not all(map(isfinite, errors + changes)):
        raise RuntimeError(f"Nonfinite split-grid diagnostics at layer {layer}")

    return max(changes), max(errors, key=abs)


def _adaptive_integral(
    probability: ProbabilityFn,
    z: torch.Tensor,
    layer: int,
    initial_nodes: int,
    max_nodes: int,
    batch: int,
    path_power: float,
    tolerance: float,
) -> tuple[torch.Tensor, LayerCheck]:
    zero, endpoint = _endpoints(probability, z, batch, layer)
    delta = endpoint - zero

    alternate_split = 0.5 ** (1 / path_power)
    if not 0 < alternate_split < 1 or alternate_split == 0.5:
        alternate_split = _FALLBACK_SPLIT
    split_points = (0.5, alternate_split)

    def integrate(count, split=None) -> torch.Tensor:
        return _integrate_layer(probability, z, count, batch, path_power, z.device, split_at=split)

    node_count = initial_nodes
    if node_count == max_nodes and node_count > 1:
        node_count //= 2

    previous_score, previous_steps = None, None
    previous_splits = ()

    while True:
        score = integrate(node_count)
        score_sum = float(score.sum())
        error = score_sum - delta
        change = None if previous_score is None else float((score - previous_score).abs().max())

        if not isfinite(error) or (change is not None and not isfinite(change)):
            raise RuntimeError(f"Nonfinite IG diagnostics at layer {layer}")

        primary_converged = (
            node_count >= initial_nodes
            and abs(error) <= tolerance
            and change is not None
            and change <= _COORDINATE_TOLERANCE
        )

        split_change, split_error = None, None
        if (
            previous_steps is not None
            and previous_steps >= 2
            and (primary_converged or previous_splits)
        ):
            if not previous_splits:
                previous_splits = tuple(integrate(previous_steps, p) for p in split_points)

            splits = tuple(integrate(node_count, p) for p in split_points)
            split_change, split_error = _split_diagnostics(
                score, splits, previous_splits, delta, layer
            )
            previous_splits = splits

        converged = (
            primary_converged
            and split_change is not None
            and split_change <= _COORDINATE_TOLERANCE
            and split_error is not None
            and abs(split_error) <= tolerance
        )

        if converged or node_count >= max_nodes:
            break

        previous_score, previous_steps = score, node_count
        node_count = min(max(initial_nodes, node_count * 2), max_nodes)

    return score, LayerCheck(
        layer=layer,
        steps=node_count,
        quadrature=f"Gauss-Legendre alpha=t^{path_power}",
        zero_p=zero,
        endpoint_p=endpoint,
        sum=score_sum,
        completeness_error=error,
        previous_steps=previous_steps,
        max_coordinate_change=change,
        max_split_coordinate_change=split_change,
        split_completeness_error=split_error,
        coordinate_tolerance=_COORDINATE_TOLERANCE,
        converged=converged,
    )


def integrated_gradients(
    adapter: Adapter,
    ids: torch.Tensor,
    capture: Capture,
    target: int,
    steps: int = config.DEFAULT_IG_STEPS,
    batch: int = config.DEFAULT_IG_BATCH,
    max_nodes: int = config.DEFAULT_IG_MAX_NODES,
    min_nodes: Sequence[int] | None = None,
    *,
    path_power: float = config.DEFAULT_PATH_POWER,
    completeness_tolerance: float = DEFAULT_COMPLETENESS_TOLERANCE,
    layer_progress: LayerProgress | None = None,
    guard: Guard | None = None,
    forward_at_layer: Callable[[torch.Tensor, int], Any] | None = None,
) -> IGResult:
    states, starting_floors = _validate_inputs(
        ids,
        capture,
        target,
        steps=steps,
        batch=batch,
        max_nodes=max_nodes,
        min_nodes=min_nodes,
        path_power=path_power,
        completeness_tolerance=completeness_tolerance,
    )

    arrays = []
    checks = []

    for layer_idx, (state, floor) in enumerate(zip(states, starting_floors, strict=True)):

        def target_probability(replacement: torch.Tensor, layer_idx=layer_idx) -> torch.Tensor:
            if guard is not None:
                guard()

            batch_ids = ids.expand(len(replacement), -1)
            with adapter.intervention(replacement=(layer_idx, replacement)):
                if forward_at_layer is None:
                    result = adapter.forward(batch_ids)
                else:
                    result = forward_at_layer(batch_ids, layer_idx)

                logits = result.logits[:, -1].float()
                if target >= logits.shape[-1]:
                    raise ValueError(
                        f"target {target} is outside vocabulary size "
                        f"{logits.shape[-1]} at layer {layer_idx}"
                    )

                return logits.softmax(-1)[:, target]

        z = state["z"].detach().to(adapter.dtype)

        score, check = _adaptive_integral(
            target_probability,
            z,
            layer_idx,
            max(steps, floor),
            max_nodes,
            batch,
            path_power,
            completeness_tolerance,
        )

        arrays.append(score.detach().cpu().numpy())
        checks.append(check)

        if layer_progress is not None:
            layer_progress(layer_idx, check)

    return np.stack(arrays), checks
