from __future__ import annotations

import heapq
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional

from ..config import DEFAULT_NLA_K, Guard

if TYPE_CHECKING:
    from ..attention import Adapter, Capture

_MIN_BATCH = 8
_MAX_BATCH = 32
_MEMORY_SAFETY_FACTOR = 3
_BOUND_TOLERANCE = 0.005
_GROUPED_THRESHOLD = 50
_LEADING_TOKENS = 128
_CHANNEL_CHUNK = 256
_LAYER_SEARCH_CENTER = 0.75

NLAResult = tuple[
    NDArray[np.float64], NDArray[np.float64] | None, dict[str, int | float | str | bool]
]


class _LayerInputs(TypedDict):
    state: dict[str, torch.Tensor]
    target: int
    directions: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    origin: torch.Tensor
    upper: torch.Tensor


def _candidate_batch(adapter: Adapter, captures: Sequence[Capture], k: int) -> int:
    if k <= _GROUPED_THRESHOLD or adapter.device.type != "cuda":
        return _MIN_BATCH

    free, _ = torch.cuda.mem_get_info(adapter.device)
    cached = torch.cuda.memory_reserved(adapter.device) - torch.cuda.memory_allocated(
        adapter.device
    )

    longest = max(state["parts"].shape[-1] for cap in captures for state in cap["states"])
    bytes_per_candidate = adapter.U.shape[0] * adapter.U.element_size() * (3 * longest + 2)

    capacity = (free + cached) // (_MEMORY_SAFETY_FACTOR * bytes_per_candidate)
    return max(_MIN_BATCH, min(_MAX_BATCH, capacity))


def _grouped_upper(
    base: torch.Tensor,
    transformed: torch.Tensor,
    parts: torch.Tensor,
    target: int,
    weights: torch.Tensor,
    guard: Guard | None,
) -> torch.Tensor:
    token_count = min(_LEADING_TOKENS, len(base) - 1)
    leading = base.topk(token_count).indices
    tail = base.clone()
    tail[leading] = -torch.inf

    log_z = base.logsumexp(-1)
    # Jensen's inequality bounds the tail contribution using its mean direction.
    log_tail = tail.logsumexp(-1) - log_z
    tail_direction = transformed @ (tail.softmax(-1) @ weights)

    target_direction = transformed @ weights[target]
    leading_directions = functional.linear(transformed, weights[leading])
    leading_logits = base[leading] - log_z

    result = []

    for start in range(0, len(parts), _CHANNEL_CHUNK):
        if guard is not None:
            guard()

        stop = start + _CHANNEL_CHUNK
        values = parts[start:stop]
        logits = leading_logits + values[:, :, None] * leading_directions[start:stop, None]
        denominator = torch.logaddexp(
            logits.logsumexp(-1), log_tail + values * tail_direction[start:stop, None]
        )
        result.append((values * target_direction[start:stop, None] - denominator).sum(-1))

    return torch.cat(result)


def _layer_inputs(
    adapter: Adapter,
    layer: int,
    captures: Sequence[Capture],
    targets: Sequence[int],
    grouped: bool,
    guard: Guard | None,
) -> list[_LayerInputs]:
    directions = adapter.directions(layer)
    facts = []

    for capture, target in zip(captures, targets, strict=True):
        state = capture["states"][layer]
        scale = capture["scale"]
        d = directions * state["post_scale"] if adapter.key.startswith("gemma") else directions

        base = adapter.lens(state["r"], scale)
        origin = base[target] - base.logsumexp(-1)

        transformed = (d - d.mean(-1, keepdim=True)) * scale if adapter.key == "gpt2" else d * scale
        # A tangent to the concave log probability bounds each coordinate gain from above.
        grad = adapter.U[target] - base.softmax(-1) @ adapter.U
        upper = state["parts"].sum(-1) * (transformed @ grad)

        if grouped:
            upper = torch.minimum(
                upper,
                _grouped_upper(base, transformed, state["parts"], target, adapter.U, guard),
            )

        facts.append(
            _LayerInputs(
                state=state,
                target=target,
                directions=d,
                scale=scale,
                base=base,
                origin=origin,
                upper=upper,
            )
        )

    return facts


def _head_scores(adapter: Adapter, fact: _LayerInputs, guard: Guard | None) -> torch.Tensor:
    state = fact["state"]
    scores = []

    for head in range(adapter.heads):
        if guard is not None:
            guard()

        ix = slice(head * adapter.dim, (head + 1) * adapter.dim)
        vector = state["r"] + (state["z"][ix, None] * fact["directions"][ix]).sum(0)
        logits = adapter.lens(vector, fact["scale"])
        scores.append(logits[fact["target"]] - logits.logsumexp(-1) - fact["origin"])

    return torch.stack(scores)


def _coordinate_scores(
    adapter: Adapter,
    fact: _LayerInputs,
    indices: torch.Tensor,
    check: bool,
) -> tuple[torch.Tensor, float]:
    state = fact["state"]
    directions = fact["directions"][indices]
    projected = adapter.lens(directions, fact["scale"])
    logits = fact["base"][None, None, :] + (
        state["parts"][indices, :, None] * projected[:, None, :]
    )

    logp = logits[..., fact["target"]] - logits.logsumexp(-1)
    scores = (logp - fact["origin"]).sum(-1)

    error = 0.0
    if check:
        vector = state["r"] + state["parts"][indices[0], 0] * directions[0]
        direct = adapter.lens(vector, fact["scale"])
        error = float((direct - logits[0, 0]).abs().max())

    return scores, error


def _score_batch(
    adapter: Adapter,
    facts: Sequence[_LayerInputs],
    indices: torch.Tensor,
    bound: torch.Tensor,
    check: bool,
) -> tuple[torch.Tensor, float, float]:
    values = []
    reference_error = 0.0
    for fact in facts:
        scores, error = _coordinate_scores(adapter, fact, indices, check)
        reference_error = max(reference_error, error)
        values.append(scores)

    score = torch.stack(values).mean(0)
    if not torch.isfinite(score).all():
        raise RuntimeError("Nonfinite NLA")

    excess = float((score - bound[indices]).max())
    if excess > _BOUND_TOLERANCE:
        raise RuntimeError("NLA screening upper bound violated")

    return score, reference_error, excess


def nla_pair(
    adapter: Adapter,
    captures: Sequence[Capture],
    targets: Sequence[int],
    k: int = DEFAULT_NLA_K,
    *,
    include_heads: bool = True,
    guard: Guard | None = None,
) -> NLAResult:
    num_layers = len(adapter.layers)
    coords = np.full((num_layers, adapter.channels), -np.inf)
    heads = np.empty((num_layers, adapter.heads)) if include_heads else None

    heap: list[float] = []
    evaluated = 0
    screened = 0
    reference_error = 0.0
    max_bound_excess = 0.0

    batch = _candidate_batch(adapter, captures, k)
    grouped = k > _GROUPED_THRESHOLD and adapter.device.type in {"cuda", "mps"}

    # Visit deeper layers first to raise the top-k cutoff early. Only the bound prunes candidates.
    center = _LAYER_SEARCH_CENTER * num_layers
    for layer_idx in sorted(range(num_layers), key=lambda i: abs(i - center)):
        if guard is not None:
            guard()

        facts = _layer_inputs(adapter, layer_idx, captures, targets, grouped, guard)
        if heads is not None:
            head_scores = [_head_scores(adapter, fact, guard) for fact in facts]
            heads[layer_idx] = torch.stack(head_scores).mean(0).cpu().numpy()

        bound = torch.stack([f["upper"] for f in facts]).mean(0)
        sorted_bound, order = bound.sort(descending=True)
        positions = order.cpu().numpy()
        batch_bounds = sorted_bound[::batch].tolist()

        for batch_idx, upper in enumerate(batch_bounds):
            if guard is not None:
                guard()

            start = batch_idx * batch
            if len(heap) == k and upper + _BOUND_TOLERANCE < heap[0]:
                screened += len(order) - start
                break

            window = slice(start, start + batch)
            indices = order[window]
            score, error, excess = _score_batch(adapter, facts, indices, bound, evaluated == 0)
            reference_error = max(reference_error, error)
            max_bound_excess = max(max_bound_excess, excess)

            values = score.cpu().tolist()
            coords[layer_idx, positions[window]] = values

            for value in values:
                if len(heap) < k:
                    heapq.heappush(heap, value)
                elif value > heap[0]:
                    heapq.heapreplace(heap, value)

            evaluated += len(indices)

    diagnostics = dict(
        evaluated=evaluated,
        screened=screened,
        direct_logit_error=reference_error,
        max_bound_excess=max_bound_excess,
        candidate_batch=batch,
        grouped_screening=grouped,
        screening=(
            "concavity upper bound for sum of source-position scores; "
            f"mean over calibration prompts; numerical guard {_BOUND_TOLERANCE}"
        ),
    )
    return coords, heads, diagnostics
