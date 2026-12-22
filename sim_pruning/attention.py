from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

import torch
from huggingface_hub import snapshot_download
from torch.nn import functional
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel

from . import config
from .attribution.ig import (
    DEFAULT_COMPLETENESS_TOLERANCE,
    IGResult,
    LayerProgress,
    integrated_gradients,
)
from .attribution.nla import NLAResult, nla_pair
from .config import Guard

if TYPE_CHECKING:
    from transformers import Gemma3ForCausalLM, Qwen2ForCausalLM

_RELATIVE_ERROR_EPS = 1e-12
_DEFAULT_RMS_NORM_EPS = 1e-6


class ModelOutput(Protocol):
    logits: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None


class Capture(TypedDict):
    states: list[dict[str, torch.Tensor]]
    scale: torch.Tensor
    logits: torch.Tensor
    reconstruction_relative_error: float
    reconstruction_details: dict[str, float | None]


MODELS = {
    "gpt2": ("openai-community/gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519"),
    "gemma-pt": ("google/gemma-3-4b-pt", "cc012e0a6d0787b4adcc0fa2c4da74402494554d"),
    "gemma-it": ("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767"),
    "qwen": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    "qwen-7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
}


def _relative_error(expected: torch.Tensor, actual: torch.Tensor) -> float:
    return float((expected - actual).abs().max() / (actual.abs().max() + _RELATIVE_ERROR_EPS))


def _load_gemma(path: str, dtype: torch.dtype) -> Gemma3ForCausalLM:
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import Gemma3ForCausalLM

    cfg = AutoConfig.from_pretrained(path).text_config
    cfg._attn_implementation = "eager"
    with init_empty_weights():
        model = Gemma3ForCausalLM(cfg)

    for shard in sorted(Path(path).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            state = {
                name.removeprefix("language_model."): handle.get_tensor(name).to(dtype)
                for name in handle.keys()
                if name.startswith("language_model.")
            }
        model.load_state_dict(state, strict=False, assign=True)

    model.tie_weights()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Incomplete Gemma language model checkpoint")

    return model


class Adapter:
    model: GPT2LMHeadModel | Gemma3ForCausalLM | Qwen2ForCausalLM
    layers: torch.nn.ModuleList
    heads: int
    dim: int
    kv_heads: int

    def __init__(
        self,
        key: str,
        device: str | torch.device = "mps",
        dtype: torch.dtype | None = None,
        local_only: bool = True,
    ) -> None:
        self.guard: Guard | None = None
        self.key = key
        self.device = torch.device(device)
        self.dtype = dtype or (torch.float32 if key == "gpt2" else torch.bfloat16)

        self.repository, self.revision = MODELS[key]
        self.path = snapshot_download(
            self.repository,
            revision=self.revision,
            local_files_only=local_only,
            allow_patterns=[
                "*.safetensors",
                "*.json",
                "tokenizer.model",
                "vocab.txt",
                "merges.txt",
            ],
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)

        if key.startswith("gemma"):
            self.model = _load_gemma(self.path, self.dtype)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.path,
                torch_dtype=self.dtype,
                attn_implementation="eager",
                local_files_only=True,
            )

        # Transformers wraps Module.to, so use its bound PyTorch signature here.
        cast(torch.nn.Module, self.model).eval().requires_grad_(False).to(self.device)
        self.cfg = self.model.config
        self._configure_attention()
        self.U = self.model.lm_head.weight.float()
        self.mask_validation_count = 0

    def _configure_attention(self) -> None:
        if isinstance(self.model, GPT2LMHeadModel):
            self.layers = self.model.transformer.h
            self.finalnorm = self.model.transformer.ln_f
            self.heads = self.model.config.n_head
            self.dim = self.model.config.n_embd // self.heads
            self.kv_heads = self.heads
        else:
            self.layers = self.model.model.layers
            self.finalnorm = self.model.model.norm
            cfg = self.model.config
            self.heads = cfg.num_attention_heads
            self.dim = getattr(cfg, "head_dim", cfg.hidden_size // self.heads)
            self.kv_heads = cfg.num_key_value_heads

        self.channels = self.heads * self.dim

    def attn(self, layer_idx: int) -> torch.nn.Module:
        name = "attn" if self.key == "gpt2" else "self_attn"
        return self.layers[layer_idx].get_submodule(name)

    def proj(self, layer_idx: int) -> torch.nn.Module:
        name = "c_proj" if self.key == "gpt2" else "o_proj"
        return self.attn(layer_idx).get_submodule(name)

    def directions(self, layer_idx: int) -> torch.Tensor:
        w = self.proj(layer_idx).get_parameter("weight")
        return w.float() if self.key == "gpt2" else w.float().T

    def encode(self, prompt: str, chat: bool = False) -> torch.Tensor:
        if chat:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt + " Answer with one word only."}],
                tokenize=False,
                add_generation_prompt=True,
            )

        return self.tokenizer(
            prompt,
            add_special_tokens=not (self.key == "gpt2" or chat),
            return_tensors="pt",
        )["input_ids"].to(self.device)

    def forward(self, ids: torch.Tensor, attentions: bool = False) -> ModelOutput:
        if self.guard is not None:
            self.guard()

        return self.model(
            input_ids=ids, use_cache=False, output_attentions=attentions, logits_to_keep=1
        )

    def accepted(self, answer: str) -> list[int]:
        ids = set()

        for a in {answer, answer.lower(), answer.title(), answer.upper()}:
            for s in [a, " " + a]:
                t = self.tokenizer.encode(s, add_special_tokens=False)
                if len(t) == 1:
                    ids.add(t[0])

        return sorted(ids)

    def metrics(self, logits: torch.Tensor, target: int, accepted: list[int]) -> dict[str, Any]:
        z = logits.detach().float()
        logp = z.log_softmax(-1)
        top = int(z.argmax())

        return dict(
            p=float(logp[target].exp()),
            logp=float(logp[target]),
            accepted_p=float(logp[accepted].exp().sum()),
            rank=int((z > z[target]).sum()) + 1,
            top_id=top,
            top=self.tokenizer.decode(top),
            correct=top in accepted,
        )

    @contextlib.contextmanager
    def intervention(
        self,
        mask: Sequence[Sequence[int]] | None = None,
        replacement: tuple[int, torch.Tensor] | None = None,
    ) -> Generator[None, None, None]:
        grouped = {}
        for layer, channel in mask or []:
            grouped.setdefault(int(layer), []).append(int(channel))

        if replacement is not None:
            grouped.setdefault(replacement[0], [])

        with contextlib.ExitStack() as hooks:
            for layer_idx, indices in grouped.items():

                def hook(module, args, layer_idx=layer_idx, indices=indices):
                    x = args[0]
                    edited = x.clone()

                    if replacement is not None and layer_idx == replacement[0]:
                        edited[:, -1, :] = replacement[1].to(x.dtype)
                    elif indices:
                        edited[:, -1, indices] = 0

                        keep = torch.ones(x.shape[-1], device=x.device, dtype=torch.bool)
                        keep[indices] = False

                        if (
                            not torch.equal(edited[:, :-1, :], x[:, :-1, :])
                            or not torch.equal(edited[:, -1, keep], x[:, -1, keep])
                            or torch.count_nonzero(edited[:, -1, indices])
                        ):
                            raise RuntimeError("Mask changed an unintended coordinate or position")
                        self.mask_validation_count += 1

                    return (edited, *args[1:])

                hooks.enter_context(self.proj(layer_idx).register_forward_pre_hook(hook))

            yield

    def _collect(self, ids: torch.Tensor):
        states = [{} for _ in self.layers]
        final = {}

        def save(out, key):
            def hook(module, args, output=None):
                value = args[0] if output is None else output
                selected = value[0] if key == "v" else value[0, -1]
                out[key] = selected.detach().clone()

            return hook

        with contextlib.ExitStack() as hooks, torch.no_grad():
            for i, block in enumerate(self.layers):
                state = states[i]
                projection = self.proj(i)
                attention = self.attn(i)
                values = attention.get_submodule("c_attn" if self.key == "gpt2" else "v_proj")

                hooks.enter_context(block.register_forward_pre_hook(save(state, "r")))
                hooks.enter_context(projection.register_forward_pre_hook(save(state, "z")))
                hooks.enter_context(projection.register_forward_hook(save(state, "projected")))
                hooks.enter_context(values.register_forward_hook(save(state, "v")))

                if self.key.startswith("gemma"):
                    norm = block.get_submodule("post_attention_layernorm")
                    hooks.enter_context(norm.register_forward_pre_hook(save(state, "post")))

            hooks.enter_context(self.finalnorm.register_forward_pre_hook(save(final, "r")))
            out = self.forward(ids, True)

        return out, states, final["r"].float()

    def _reconstruct(
        self, layer: int, state, attention: torch.Tensor
    ) -> tuple[float, float, float]:
        values = state.pop("v").float()
        if self.key == "gpt2":
            start = 2 * self.channels
            values = values[:, start:]

        values = values.reshape(-1, self.kv_heads, self.dim).repeat_interleave(
            self.heads // self.kv_heads, dim=1
        )
        weights = attention[0, :, -1, :].float().T
        # Summing source positions in [channel, position] must recover the last context vector.
        parts = (weights[:, :, None] * values).reshape(-1, self.channels).T

        state["parts"] = parts
        state["r"] = state["r"].float()
        state["z"] = z = state["z"].float()
        context_error = _relative_error(parts.sum(-1), z)

        projected = state.pop("projected").float()
        reconstructed = z @ self.directions(layer)
        bias = getattr(self.proj(layer), "bias", None)
        if bias is not None:
            reconstructed = reconstructed + bias.float()
        projection_error = _relative_error(reconstructed, projected)

        norm_error = 0.0
        if self.key.startswith("gemma"):
            post = state["post"].float()
            norm = self.layers[layer].get_submodule("post_attention_layernorm")
            factor = (1 + norm.get_parameter("weight").float()) / (
                post.square().mean() + self.cfg.rms_norm_eps
            ).sqrt()
            state["post_scale"] = factor

            actual = norm(projected.to(self.dtype)).float()
            norm_error = _relative_error(reconstructed * factor, actual)

        return context_error, projection_error, norm_error

    def _final_scale(self, h: torch.Tensor) -> tuple[torch.Tensor, float]:
        norm = self.finalnorm
        if isinstance(norm, torch.nn.LayerNorm):
            denominator = (h.var(unbiased=False) + norm.eps).sqrt()
            scale = norm.get_parameter("weight").float() / denominator
            expected_final = (h - h.mean()) * scale + norm.get_parameter("bias").float()
        else:
            eps = getattr(norm, "eps", getattr(self.cfg, "rms_norm_eps", _DEFAULT_RMS_NORM_EPS))
            denominator = (h.square().mean() + eps).sqrt()
            gamma = norm.weight.float() + (1 if self.key.startswith("gemma") else 0)
            scale = gamma / denominator
            expected_final = h * scale

        actual_final = norm(h.to(self.dtype)).float()
        return scale, _relative_error(expected_final, actual_final)

    def capture(self, ids: torch.Tensor) -> Capture:
        out, states, final = self._collect(ids)

        attentions = out.attentions
        if attentions is None:
            raise RuntimeError("Model did not return attention weights")

        errors = [
            self._reconstruct(layer, state, attentions[layer]) for layer, state in enumerate(states)
        ]
        context, projection, postnorm = zip(*errors, strict=True)
        scale, final_error = self._final_scale(final)

        details = dict(
            context=max(context),
            output_projection=max(projection),
            post_attention_norm=max(postnorm) if self.key.startswith("gemma") else None,
            final_norm=final_error,
        )

        return Capture(
            states=states,
            scale=scale,
            logits=out.logits[0, -1].detach().float(),
            reconstruction_relative_error=max(v for v in details.values() if v is not None),
            reconstruction_details=details,
        )

    def lens(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if self.key == "gpt2":
            x = x - x.mean(-1, keepdim=True)
        return functional.linear(x * scale, self.U)

    def nla_pair(
        self,
        captures: Sequence[Capture],
        targets: Sequence[int],
        k: int = config.DEFAULT_NLA_K,
        *,
        include_heads: bool = True,
    ) -> NLAResult:
        return nla_pair(self, captures, targets, k=k, include_heads=include_heads, guard=self.guard)

    def ig(
        self,
        ids: torch.Tensor,
        cap: Capture,
        target: int,
        steps: int = config.DEFAULT_IG_STEPS,
        batch: int = config.DEFAULT_IG_BATCH,
        max_nodes: int = config.DEFAULT_IG_MAX_NODES,
        min_nodes: Sequence[int] | None = None,
        *,
        path_power: float = config.DEFAULT_PATH_POWER,
        completeness_tolerance: float = DEFAULT_COMPLETENESS_TOLERANCE,
        layer_progress: LayerProgress | None = None,
        forward_at_layer: Callable[[torch.Tensor, int], ModelOutput] | None = None,
    ) -> IGResult:
        def report_layer(layer, checks):
            if checks["steps"] > steps:
                error = checks["completeness_error"]
                print("IG_REFINE", self.key, layer, checks["steps"], error, flush=True)

            if layer_progress is not None:
                layer_progress(layer, checks)

        return integrated_gradients(
            self,
            ids,
            cap,
            target,
            steps=steps,
            batch=batch,
            max_nodes=max_nodes,
            min_nodes=min_nodes,
            path_power=path_power,
            completeness_tolerance=completeness_tolerance,
            layer_progress=report_layer,
            forward_at_layer=forward_at_layer,
            guard=self.guard if forward_at_layer is not None else None,
        )

    def measure(
        self,
        ids: torch.Tensor,
        target: int,
        accepted: list[int],
        mask: Sequence[Sequence[int]] = (),
    ) -> dict[str, Any]:
        with torch.no_grad(), self.intervention(mask=mask):
            z = self.forward(ids).logits[0, -1]

        return self.metrics(z, target, accepted)

    def hooks(self) -> int:
        return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in self.model.modules())
