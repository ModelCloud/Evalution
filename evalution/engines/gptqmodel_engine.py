# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import importlib
import inspect
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalution.config import Model
from evalution.engines.base import BaseEnginePagedBatchingConfig
from evalution.engines.memory import resolve_dtype
from evalution.engines.transformers import (
    TransformersSession,
    _effective_attn_implementation,
    _resolve_paged_attention,
    _warn_pending_nogil_transformers_pr_once,
)
from evalution.engines.transformers_common import (
    _TransformersCommonConfig,
    _base_attn_implementation,
    _clone_prepare_tokenizer,
    _normalize_tokenizer_special_tokens,
    _load_tokenizer_from_model,
    _resolve_tokenizer_source,
    _requests_paged_attention,
    _resolve_input_device,
    _seed_with_internal_apis,
    _seed_transformer_runtime,
    transformers_continuous_batching_support,
)
from evalution.logbar import get_logger

# Evalution only supports GPTQModel backends that expose a local HF-style model object.
_UNSUPPORTED_GPTQMODEL_BACKENDS = frozenset({"mlx", "sglang", "vllm"})
# GPTQModel auto mode currently prefers Marlin on CUDA, but Marlin cannot build here without
# the sparse CUDA toolkit headers that ship with the full developer install.
_CUDA_CUSPARSE_HEADER = Path("/usr/local/cuda/include/cusparse.h")


@dataclass(slots=True)
class _LoadedGPTQModelRuntime:
    # Bundle the GPTQModel runtime objects so session construction can stay deterministic.
    """Define the loaded gptqmodel runtime helper class."""
    model_wrapper: Any
    model: Any
    tokenizer: Any
    prepare_tokenizer: Any | None
    input_device: Any
    requested_attn_implementation: str | None
    resolved_backend: str | None
    quant_method: str | None
    runtime_format: str | None


@dataclass(slots=True)
class GPTQModel(BaseEnginePagedBatchingConfig, _TransformersCommonConfig):
    # Load quantized Hugging Face-compatible checkpoints through GPTQModel.
    """Define the gptqmodel helper class."""
    backend: str = "auto"

    # Reuse the same paged-attention feature gating as the native transformer engine.
    def build(self, model: Model) -> TransformersSession:
        """Build build."""
        supports_continuous_batching, reason = transformers_continuous_batching_support()
        if not supports_continuous_batching and _requests_paged_attention(self.attn_implementation):
            raise ValueError(
                "paged attn_implementation requires a transformers build with continuous batching support"
            )

        if supports_continuous_batching:
            _warn_pending_nogil_transformers_pr_once()

        self.resolved_engine = "GPTQModel"
        return GPTQModelSession.from_config(
            self,
            model,
            supports_continuous_batching=supports_continuous_batching,
        )


@dataclass(slots=True)
class GPTQModelSession(TransformersSession):
    # Keep the GPTQModel wrapper alive so quantized kernels and metadata outlive the inner HF
    # model, while inheriting the shared queued request/result path from TransformersSession.
    """Define the gptqmodel session helper class."""
    model_wrapper: Any | None = field(default=None, repr=False)
    resolved_backend: str | None = None
    quant_method: str | None = None
    runtime_format: str | None = None

    @classmethod
    def from_config(
        cls,
        config: GPTQModel,
        model_config: Model,
        *,
        supports_continuous_batching: bool,
    ) -> GPTQModelSession:
        """Implement from config for gptqmodel session."""
        runtime = load_gptqmodel_runtime(config, model_config)
        raw_attn_implementation = config.attn_implementation or runtime.requested_attn_implementation
        paged_attention_enabled = supports_continuous_batching and _resolve_paged_attention(
            attn_implementation=raw_attn_implementation,
            model=runtime.model,
            input_device=runtime.input_device,
        )
        effective_attn_implementation = _effective_attn_implementation(
            raw_attn_implementation,
            paged_attention_enabled=paged_attention_enabled,
        )
        generation_backend = "continuous_batching" if paged_attention_enabled else "generate"
        get_logger().info(
            "gptqmodel attention requested=%s effective=%s backend=%s paged_attention=%s quant_backend=%s",
            raw_attn_implementation,
            effective_attn_implementation,
            generation_backend,
            paged_attention_enabled,
            runtime.resolved_backend,
        )

        return cls(
            config=config,
            model_config=model_config,
            model=runtime.model,
            tokenizer=runtime.tokenizer,
            prepare_tokenizer=runtime.prepare_tokenizer,
            input_device=runtime.input_device,
            requested_attn_implementation=raw_attn_implementation,
            effective_attn_implementation=effective_attn_implementation,
            paged_attention_enabled=paged_attention_enabled,
            generation_backend=generation_backend,
            model_wrapper=runtime.model_wrapper,
            resolved_backend=runtime.resolved_backend,
            quant_method=runtime.quant_method,
            runtime_format=runtime.runtime_format,
        )

    # Surface GPTQModel-specific runtime details in addition to the shared transformer execution data.
    def describe_execution(self) -> dict[str, Any]:
        """Implement describe execution for gptqmodel session."""
        execution = super(GPTQModelSession, self).describe_execution()
        execution.update(
            {
                "quantized_backend": self.resolved_backend,
                "quant_method": self.quant_method,
                "runtime_format": self.runtime_format,
            }
        )
        return execution

    # Release the outer GPTQModel wrapper along with the inherited paged-manager and HF resources.
    def close(self) -> None:
        """Release the resources owned by this object."""
        with self._generation_lock:
            with self._prepare_tokenizer_lock:
                with self._tokenizer_lock:
                    with self._state_lock:
                        with suppress(Exception):
                            del self.model_wrapper
        super(GPTQModelSession, self).close()


# Load tokenizer metadata through Tokenicer, then attach the already-initialized inner HF model.
def load_gptqmodel_runtime(
    config: GPTQModel,
    model_config: Model,
) -> _LoadedGPTQModelRuntime:
    """Load the GPTQModel wrapper, inner HF model, and tokenizer into one runtime bundle."""

    import torch

    _seed_transformer_runtime(config.seed)

    trust_remote_code = (
        config.trust_remote_code
        if config.trust_remote_code is not None
        else model_config.trust_remote_code
    )
    tokenizer = _load_tokenizer_from_model(
        _resolve_tokenizer_source(model_config),
        revision=model_config.revision,
        trust_remote_code=trust_remote_code,
        **model_config.tokenizer_kwargs,
    )
    tokenizer.padding_side = config.padding_side

    backend = _resolve_gptqmodel_backend(config)
    _validate_gptqmodel_backend(backend)
    gptqmodel_module = _import_gptqmodel()

    load_kwargs = {
        **model_config.model_kwargs,
        "revision": model_config.revision,
    }
    resolved_dtype = resolve_dtype(config.dtype)
    if resolved_dtype is not None and (
        config.dtype != "auto" or ("dtype" not in load_kwargs and "torch_dtype" not in load_kwargs)
    ):
        load_kwargs["dtype"] = resolved_dtype
    if config.dtype != "auto" and "dtype" in load_kwargs:
        load_kwargs.pop("torch_dtype", None)

    raw_attn_implementation = config.attn_implementation
    attn_implementation = _base_attn_implementation(raw_attn_implementation)
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    device = config.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    wrapper = gptqmodel_module.GPTQModel.load(
        model_id_or_path=model_config.path,
        **_gptqmodel_placement_kwargs(
            gptqmodel_module.GPTQModel.load,
            device_map=config.device_map,
            device=device,
            explicit_device=config.device,
        ),
        backend=backend,
        trust_remote_code=trust_remote_code,
        **load_kwargs,
    )
    freeze = getattr(wrapper, "requires_grad_", None)
    if callable(freeze):
        freeze(False)
    wrapper.eval()

    model = getattr(wrapper, "model", wrapper)
    _seed_with_internal_apis(model, config.seed)
    _seed_with_internal_apis(wrapper, config.seed)
    if config.device_map is None:
        input_device = torch.device(device)
    else:
        input_device = _resolve_input_device(model, prefer=config.device)
    _normalize_tokenizer_special_tokens(tokenizer=tokenizer, model=model)

    requested_attn_implementation = (
        raw_attn_implementation
        or getattr(model.config, "_attn_implementation", None)
        or getattr(model.config, "attn_implementation", None)
    )
    quantize_config = getattr(wrapper, "quantize_config", None)

    return _LoadedGPTQModelRuntime(
        model_wrapper=wrapper,
        model=model,
        tokenizer=tokenizer,
        prepare_tokenizer=_clone_prepare_tokenizer(
            tokenizer=tokenizer,
            model_config=model_config,
            trust_remote_code=trust_remote_code,
            model=model,
        ),
        input_device=input_device,
        requested_attn_implementation=requested_attn_implementation,
        resolved_backend=_detect_loaded_backend(wrapper),
        quant_method=_enum_value(getattr(quantize_config, "method", None)),
        runtime_format=_enum_value(
            getattr(quantize_config, "runtime_format", None)
            or getattr(quantize_config, "format", None)
        ),
    )


# Map Evalution's Accelerate-style device_map onto the keywords the installed GPTQModel accepts.
def _gptqmodel_placement_kwargs(
    load_fn: Any,
    *,
    device_map: str | dict[str, Any] | None,
    device: str,
    explicit_device: str | None,
) -> dict[str, Any]:
    """Translate Evalution's placement options into ``GPTQModel.load`` keywords.

    GPTQModel releases that load weights through ``gptqmodel.weight_loader`` reject
    Accelerate's ``device_map`` keyword (even ``device_map=None``) and take
    ``placement=`` instead. Older releases still accept ``device_map``.
    """

    if device_map is None:
        return {"device": device}

    try:
        parameters = inspect.signature(load_fn).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "placement" in parameters:
        # Accelerate's "auto" maps to GPTQModel's backend-neutral automatic placement.
        placement = "accel:auto" if device_map == "auto" else device_map
        kwargs: dict[str, Any] = {"placement": placement}
    else:
        kwargs = {"device_map": device_map}
    if explicit_device is not None:
        kwargs["device"] = explicit_device
    return kwargs


# Import the installed package directly so engine behavior follows the active Python environment.
def _import_gptqmodel() -> Any:
    """Import GPTQModel from the active Python environment."""
    try:
        return importlib.import_module("gptqmodel")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "gptqmodel is not importable; install the optional `gptqmodel` dependency"
        ) from exc


def _normalize_gptqmodel_backend(backend: Any) -> str:
    """Normalize GPTQModel backend enums and user strings to one lowercase token."""

    value = getattr(backend, "value", backend)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("backend must be a non-empty string")
    return value.strip().lower()


def _resolve_gptqmodel_backend(config: GPTQModel) -> str:
    """Prefer a stable CUDA backend when GPTQModel auto mode would select unusable Marlin kernels."""

    import torch

    backend = _normalize_gptqmodel_backend(config.backend)
    if backend != "auto":
        return backend

    requested_device = str(config.device).lower() if config.device is not None else None
    if requested_device is not None and not requested_device.startswith("cuda"):
        return backend
    if not torch.cuda.is_available():
        return backend
    if _CUDA_CUSPARSE_HEADER.exists():
        return backend

    get_logger().warning(
        "GPTQModel auto backend would consider Marlin, but %s is missing; preferring gptq_triton",
        _CUDA_CUSPARSE_HEADER,
    )
    return "gptq_triton"


# External runtimes bypass the direct HF model API that Evalution uses for token scoring and paged
# continuous batching, so keep this engine on GPTQModel's local kernels only.
def _validate_gptqmodel_backend(backend: str) -> None:
    """Validate gptqmodel backend."""
    if backend in _UNSUPPORTED_GPTQMODEL_BACKENDS:
        raise ValueError(
            "GPTQModel only supports native GPTQModel/HF-style backends; "
            "vllm, sglang, and mlx are incompatible with Evalution scoring"
        )


def _detect_loaded_backend(wrapper: Any) -> str | None:
    """Read back the effective quantized backend from the loaded module graph when available."""

    for module in getattr(getattr(wrapper, "model", None), "modules", lambda: [])():
        backend = getattr(module, "backend", None)
        if backend is not None:
            return _enum_value(backend)
    return None


def _enum_value(value: Any) -> str | None:
    """Convert enum-like values into stable strings for execution metadata and tests."""

    if value is None:
        return None
    return str(getattr(value, "value", value))
