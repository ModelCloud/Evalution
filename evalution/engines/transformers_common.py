# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import gc
import os
import random
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from itertools import chain, islice
from pathlib import Path
from statistics import mean
from typing import Any

import pcre
from packaging.version import Version

from evalution.config import Model
from evalution.engines.base import (
    BaseEngineTransformersRuntimeConfig,
    BaseInferenceSession,
    GenerationOutput,
    GenerationRequest,
    LoglikelihoodOutput,
    LoglikelihoodRequest,
    RollingLoglikelihoodOutput,
    RollingLoglikelihoodRequest,
    SharedEngineConfig,
)
from evalution.engines.continuous import stream_request_results
from evalution.engines.memory import build_memory_profile, gib_to_bytes, resolve_dtype
from evalution.logbar import get_logger, loglikelihood_progress_title, manual_progress

# Keep engine defaults and compatibility flags explicit at module scope.
_AUTO_BATCH_SIZE = "auto"
# PyPI source distributions first ship `generation/continuous_batching` in transformers 4.56.0.
_CONTINUOUS_BATCHING_MIN_TRANSFORMERS_VERSION = Version("4.56.0")
_UNEXPECTED_LOADER_KWARG_PATTERN = pcre.compile(r"unexpected keyword argument '([^']+)'")
_AUTO_BATCH_LADDER = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    40,
    48,
    64,
    80,
    96,
    128,
    160,
    192,
    256,
    320,
    384,
    512,
    640,
    768,
    896,
    1024,
    1280,
    1536,
    2048,
)
# Halve the batch at most this many times when a resolved batch still runs out of memory.
_AUTO_BATCH_OOM_MAX_RETRIES = 6
_TRANSFORMERS_NO_TIE_WEIGHTS_PATCH_LOCK = threading.Lock()
_TRANSFORMERS_NO_TIE_WEIGHTS_ACTIVE: ContextVar[bool] = ContextVar(
    "evalution_transformers_no_tie_weights_active",
    default=False,
)
# Let benchmarks that already own a public progress bar suppress the internal chunk-level scorer bar.
_LOGLIKELIHOOD_DISABLE_CHUNK_PROGRESS_METADATA_KEY = (
    "_evalution_disable_loglikelihood_chunk_progress"
)


def _is_recoverable_cache_runtime_error(exc: RuntimeError) -> bool:
    """Identify narrow cache-API runtime mismatches that can safely use the old scorer."""
    try:
        import torch

        if isinstance(exc, torch.OutOfMemoryError):
            return False
    except (ImportError, AttributeError):
        pass
    message = str(exc).lower()
    fatal_markers = (
        "out of memory",
        "illegal memory access",
        "device-side assert",
        "launch failure",
        "misaligned address",
        "unspecified launch failure",
        "cuda error",
    )
    if any(marker in message for marker in fatal_markers):
        return False
    compatibility_markers = (
        "past_key_values",
        "batch_select_indices",
        "batch_repeat_interleave",
        "cache object",
        "cache type",
        "unsupported cache",
    )
    return any(marker in message for marker in compatibility_markers)


@dataclass(slots=True)
class _ScoringChunk:
    # Track one model forward slice plus which token span contributes to the score.
    """Define the scoring chunk helper class."""
    request_index: int
    input_ids: list[int]
    score_start: int
    score_count: int
    metadata: dict[str, Any]


@dataclass(slots=True)
class _LoadedTransformerRuntime:
    # Bundle the shared runtime objects returned by the common model/tokenizer loader.
    """Define the loaded transformer runtime helper class."""
    model: Any
    tokenizer: Any
    prepare_tokenizer: Any | None
    input_device: Any
    requested_attn_implementation: str | None


@dataclass(slots=True)
class _TransformersCommonConfig(BaseEngineTransformersRuntimeConfig, SharedEngineConfig):
    # Hold the load and generation controls shared by both transformer engine variants.

    # Keep engine serialization stable across runtime APIs and test assertions.
    """Define the transformers common config helper class."""
    def to_dict(self) -> dict[str, Any]:
        """Implement to dict for transformers common config."""
        return asdict(self)


@dataclass(slots=True)
class BaseTransformerSession(BaseInferenceSession):
    # Share standard generation, scoring, and resource-management behavior across transformer engines.
    """Define the base transformer session helper class."""
    config: Any
    model_config: Model
    model: Any
    tokenizer: Any
    input_device: Any
    prepare_tokenizer: Any | None = None
    requested_attn_implementation: str | None = None
    effective_attn_implementation: str | None = None
    paged_attention_enabled: bool = False
    generation_backend: str = "generate"
    standard_batch_size_cap: int | None = None
    # Set after an OOM retry so later suites do not re-resolve to the same oversized batch.
    _oom_batch_size_ceiling: int | None = field(default=None, init=False, repr=False)
    stop_criteria_cache: dict[tuple[str, ...], Any] = field(default_factory=dict, repr=False)
    auto_batch_size_cache: dict[tuple[Any, ...], int] = field(default_factory=dict, repr=False)
    execution_logged: bool = field(default=False, repr=False)
    _generation_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _state_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _tokenizer_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _prepare_tokenizer_lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
    )
    # Direct loglikelihood forwards do not pass through the generation manager. Keep a small,
    # explicit LRU of immutable prefix caches for repeated-prefix scoring workloads.
    _loglikelihood_prefix_cache: OrderedDict[tuple[int, ...], Any] = field(
        default_factory=OrderedDict,
        init=False,
        repr=False,
    )
    _loglikelihood_prefix_cache_hits: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_misses: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_warmup_hits: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_warmup_misses: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_warmup_batches: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_warmup_prefixes: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_released_prefixes: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_release_calls: int = field(default=0, init=False, repr=False)
    _loglikelihood_prefix_cache_disabled: bool = field(default=False, init=False, repr=False)
    _loglikelihood_prefix_cache_reported: bool = field(default=False, init=False, repr=False)

    # Run fixed-batch generation for engines that do not own a paged continuous batching manager.
    def generate(
        self,
        requests: list[GenerationRequest],
        *,
        batch_size: int | None = None,
    ) -> list[GenerationOutput]:
        """Generate generate."""
        if not requests:
            return []

        with self._generation_lock:
            effective_batch_size = batch_size or self.resolve_batch_size(requests)
            with self._state_lock:
                standard_batch_size_cap = self.standard_batch_size_cap
            if standard_batch_size_cap is not None:
                effective_batch_size = min(effective_batch_size, standard_batch_size_cap)
            self._log_generation_execution()
            return self._generate_standard(requests, batch_size=effective_batch_size)

    # Score short continuation spans with direct causal-LM forwards and token log-prob gathers.
    def loglikelihood(
        self,
        requests: list[LoglikelihoodRequest],
        *,
        batch_size: int | None = None,
    ) -> list[LoglikelihoodOutput]:
        """Implement loglikelihood for base transformer session."""
        if not requests:
            return []

        with self._generation_lock:
            prepared_requests = [self._prepare_loglikelihood_request(request) for request in requests]
            effective_batch_size = batch_size or self._resolve_scoring_batch_size(prepared_requests)
            try:
                return self._score_prepared_loglikelihood_requests(
                    prepared_requests,
                    batch_size=effective_batch_size,
                )
            finally:
                self._release_loglikelihood_prefix_cache_after_call()

    # Keep log-likelihood request submission decoupled from caller iteration so suites can stream
    # rows lazily while this session keeps fixed-size scoring batches full on a worker thread.
    def loglikelihood_continuous(
        self,
        requests: Any,
        *,
        batch_size: int | None = None,
    ) -> Any:
        """Implement loglikelihood continuous for base transformer session. Preserve the fallback order expected by the surrounding caller."""
        def iterator() -> Any:
            """Implement iterator for base transformer session. Preserve the fallback order expected by the surrounding caller."""
            request_iter = iter(requests)
            if batch_size is not None:
                effective_batch_size = batch_size
                first_item = next(request_iter, None)
                if first_item is None:
                    return
                items = chain((first_item,), request_iter)
            else:
                preview_items = list(islice(request_iter, 64))
                if not preview_items:
                    return
                preview_prepared = [
                    self._prepare_loglikelihood_request(request)
                    for _request_key, request in preview_items
                ]
                effective_batch_size = self._resolve_scoring_batch_size(preview_prepared)
                items = chain(preview_items, request_iter)

            def consume_requests(
                stop_event: threading.Event,
                request_queue: Any,
                put_result: Any,
            ) -> None:
                """Implement consume requests for base transformer session."""
                with self._generation_lock:
                    prepared_batch: list[tuple[Any, tuple[list[int], list[int], dict[str, Any]]]] = []
                    for request_key, request in request_queue.iter_requests(stop_event=stop_event):
                        metadata = dict(request.metadata)
                        metadata[_LOGLIKELIHOOD_DISABLE_CHUNK_PROGRESS_METADATA_KEY] = True
                        prepared_batch.append(
                            (
                                request_key,
                                self._prepare_loglikelihood_request(
                                    replace(request, metadata=metadata)
                                ),
                            )
                        )
                        if len(prepared_batch) < effective_batch_size:
                            continue
                        self._emit_scored_loglikelihood_batch(prepared_batch, put_result)
                        prepared_batch = []

                    if prepared_batch:
                        self._emit_scored_loglikelihood_batch(prepared_batch, put_result)

            try:
                yield from stream_request_results(
                    items,
                    producer_name=f"{type(self).__name__}.loglikelihood_request_producer",
                    consumer_name=f"{type(self).__name__}.loglikelihood_request_consumer",
                    process_requests=consume_requests,
                    require_non_main_thread=self.request_executor_requires_non_main_thread,
                    request_queue_max_size=max(effective_batch_size * 2, 1),
                )
            finally:
                self._release_loglikelihood_prefix_cache_after_call()

        return iterator()

    # Score longer token sequences first and break ties deterministically.
    def _loglikelihood_request_sort_key(
        self,
        item: tuple[int, tuple[list[int], list[int], dict[str, Any]]],
    ) -> tuple[int, tuple[int, ...]]:
        """Implement loglikelihood request sort key for base transformer session."""
        _request_index, (prefix_ids, target_ids, _metadata) = item
        combined = tuple(prefix_ids + target_ids)
        return (-len(combined), combined)

    # Reuse continuation scoring to evaluate rolling text likelihood for perplexity-style suites.
    def loglikelihood_rolling(
        self,
        requests: list[RollingLoglikelihoodRequest],
        *,
        batch_size: int | None = None,
    ) -> list[RollingLoglikelihoodOutput]:
        """Implement loglikelihood rolling for base transformer session."""
        if not requests:
            return []

        scoring_requests: list[LoglikelihoodRequest] = []
        request_window_counts: list[int] = []
        with self._tokenizer_lock:
            for request in requests:
                token_list = (
                    list(request.input_ids)
                    if request.input_ids is not None
                    else self._tokenize_loglikelihood_context(request.text)
                )
                windows = list(self._rolling_loglikelihood_windows(token_list))
                request_window_counts.append(len(windows))
                for context_ids, continuation_ids in windows:
                    scoring_requests.append(
                        LoglikelihoodRequest(
                            context_input_ids=context_ids,
                            continuation_input_ids=continuation_ids,
                            metadata=dict(request.metadata),
                        )
                    )

        scored = self.loglikelihood(scoring_requests, batch_size=batch_size)
        outputs: list[RollingLoglikelihoodOutput] = []
        cursor = 0
        for request, window_count in zip(requests, request_window_counts, strict=True):
            if window_count == 0:
                outputs.append(
                    RollingLoglikelihoodOutput(
                        logprob=0.0,
                        token_count=0,
                        metadata=dict(request.metadata),
                    )
                )
                continue

            request_outputs = scored[cursor : cursor + window_count]
            cursor += window_count
            outputs.append(
                RollingLoglikelihoodOutput(
                    logprob=sum(output.logprob for output in request_outputs),
                    token_count=sum(output.token_count for output in request_outputs),
                    metadata=dict(request.metadata),
                )
            )
        return outputs

    # Feed fixed-batch engines through shared request/result queues so the caller acts as the
    # RequestProducer, this session owns the RequestConsumer loop, and user-visible yields stay
    # decoupled from backend work while suites keep one continuous API.
    def generate_continuous(
        self,
        requests: Any,
        *,
        batch_size: int | None = None,
    ) -> Any:
        """Generate continuous. Preserve the fallback order expected by the surrounding caller."""
        def iterator() -> Any:
            """Implement iterator for base transformer session. Preserve the fallback order expected by the surrounding caller."""
            request_iter = iter(requests)
            if batch_size is not None:
                effective_batch_size = batch_size
                first_item = next(request_iter, None)
                if first_item is None:
                    return
                items = chain((first_item,), request_iter)
            else:
                preview_items = list(islice(request_iter, 64))
                if not preview_items:
                    return

                effective_batch_size = self.resolve_batch_size(
                    [request for _, request in preview_items]
                )
                items = chain(preview_items, request_iter)

            # This session is the RequestConsumer here: it drains RequestQueue, batches items, and
            # executes them through the standard fixed-batch backend before sending Result items
            # back to the caller thread.
            def consume_requests(
                stop_event: threading.Event,
                request_queue: Any,
                put_result: Any,
            ) -> None:
                """Implement consume requests for base transformer session."""
                with self._generation_lock:
                    with self._state_lock:
                        standard_batch_size_cap = self.standard_batch_size_cap
                    if standard_batch_size_cap is not None:
                        capped_batch_size = min(effective_batch_size, standard_batch_size_cap)
                    else:
                        capped_batch_size = effective_batch_size
                    self._log_generation_execution()
                    for request_key, output in self._generate_standard_continuous(
                        request_queue.iter_requests(stop_event=stop_event),
                        batch_size=capped_batch_size,
                        stop_event=stop_event,
                    ):
                        put_result(request_key, output)

            yield from stream_request_results(
                items,
                producer_name=f"{type(self).__name__}.request_producer",
                consumer_name=f"{type(self).__name__}.request_consumer",
                process_requests=consume_requests,
                require_non_main_thread=self.request_executor_requires_non_main_thread,
                request_queue_max_size=max(effective_batch_size * 2, 1),
            )

        return iterator()

    # Close standard session state and release model/tokenizer references.
    def close(self) -> None:
        """Release the resources owned by this object."""
        with self._generation_lock:
            with self._prepare_tokenizer_lock:
                with self._tokenizer_lock:
                    with self._state_lock:
                        self.stop_criteria_cache.clear()
                        self.auto_batch_size_cache.clear()
                        with suppress(Exception):
                            del self.model
                        with suppress(Exception):
                            del self.tokenizer
                        with suppress(Exception):
                            del self.prepare_tokenizer
        self.gc()

    # Drop per-suite caches and ask the CUDA allocator to release unused memory.
    def gc(self) -> None:
        """Release reusable intermediate state for this object."""
        with self._generation_lock:
            with self._state_lock:
                self.stop_criteria_cache.clear()
                self.auto_batch_size_cache.clear()
                self._loglikelihood_prefix_cache.clear()
                self._loglikelihood_prefix_cache_hits = 0
                self._loglikelihood_prefix_cache_misses = 0
                self._loglikelihood_prefix_cache_warmup_hits = 0
                self._loglikelihood_prefix_cache_warmup_misses = 0
                self._loglikelihood_prefix_cache_warmup_batches = 0
                self._loglikelihood_prefix_cache_warmup_prefixes = 0
                self._loglikelihood_prefix_cache_released_prefixes = 0
                self._loglikelihood_prefix_cache_release_calls = 0
                self._loglikelihood_prefix_cache_disabled = False
                self._loglikelihood_prefix_cache_reported = False
                self.execution_logged = False
        gc.collect()
        with suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                ipc_collect = getattr(torch.cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    ipc_collect()

    # Render one request into the text prompt that the tokenizer/model should consume.
    def _render_request(self, request: GenerationRequest) -> str:
        """Render request."""
        if request.rendered_prompt is not None:
            return request.rendered_prompt
        return self._render_request_with_tokenizer(self.tokenizer, request)

    # Use the supplied tokenizer so preparation can tokenize without mutating the live tokenizer state.
    def _render_request_with_tokenizer(self, tokenizer: Any, request: GenerationRequest) -> str:
        """Render request with tokenizer."""
        if request.messages is not None:
            template_kwargs = self._default_chat_template_kwargs()
            # Request-level rendering controls remain authoritative over checkpoint defaults.
            template_kwargs.update(
                {
                    "tokenize": False,
                    "add_generation_prompt": request.add_generation_prompt,
                }
            )
            if request.chat_template_kwargs:
                template_kwargs.update(request.chat_template_kwargs)
            if request.tools:
                template_kwargs["tools"] = request.tools
            return tokenizer.apply_chat_template(
                request.messages,
                **template_kwargs,
            )
        if request.prompt is None:
            raise ValueError("generation requests must define either `prompt` or `messages`")
        return request.prompt

    # Preserve model-declared template controls such as reasoning mode during evaluator rendering.
    def _default_chat_template_kwargs(self) -> dict[str, Any]:
        """Return a copy of the checkpoint's default chat-template keyword arguments."""
        generation_config = getattr(self.model, "generation_config", None)
        template_kwargs = getattr(generation_config, "default_chat_template_kwargs", None)
        if isinstance(template_kwargs, Mapping):
            return dict(template_kwargs)
        return {}

    @property
    def batch_size(self) -> int | str:
        """Implement batch size for base transformer session."""
        return self.config.batch_size

    # Report the runtime execution mode used by the active session.
    def describe_execution(self) -> dict[str, Any]:
        """Implement describe execution for base transformer session."""
        with self._state_lock:
            return {
                "requested_attn_implementation": self.requested_attn_implementation,
                "effective_attn_implementation": self.effective_attn_implementation,
                "paged_attention": self.paged_attention_enabled,
                "generation_backend": self.generation_backend,
                "standard_batch_size_cap": self.standard_batch_size_cap,
            }

    # Let suite execution pre-render and pretokenize requests before generation starts.
    def prepare_requests(self, requests: list[GenerationRequest]) -> list[GenerationRequest]:
        """Prepare requests."""
        tokenizer = self.prepare_tokenizer or self.tokenizer
        tokenizer_lock = self._lock_for_tokenizer(tokenizer)
        with tokenizer_lock:
            prepared: list[GenerationRequest] = list(requests)
            missing_indexes: list[int] = []
            missing_prompts: list[str] = []

            for index, request in enumerate(prepared):
                if request.rendered_prompt is not None and request.input_ids is not None:
                    continue
                missing_indexes.append(index)
                missing_prompts.append(
                    request.rendered_prompt
                    if request.rendered_prompt is not None
                    else self._render_request_with_tokenizer(tokenizer, request)
                )

            if not missing_indexes:
                return prepared

            encoded = tokenizer(
                missing_prompts,
                add_special_tokens=False,
                padding=False,
            )["input_ids"]
            for index, rendered_prompt, input_ids in zip(
                missing_indexes,
                missing_prompts,
                encoded,
                strict=True,
            ):
                prepared[index] = replace(
                    prepared[index],
                    rendered_prompt=rendered_prompt,
                    input_ids=list(input_ids),
                )
            del encoded
            return prepared

    # Resolve the concrete batch size for this suite using either an explicit value or the auto heuristic.
    def resolve_batch_size(self, requests: list[GenerationRequest]) -> int:
        """Resolve batch size. Preserve the fallback order expected by the surrounding caller."""
        configured_batch_size = _normalize_batch_size(self.config.batch_size)
        if configured_batch_size != _AUTO_BATCH_SIZE:
            return configured_batch_size
        if not requests:
            return 1

        with self._generation_lock:
            stats = self._batch_size_stats(requests)
            cache_key = (
                stats["row_count"],
                stats["min_prompt_tokens"],
                stats["avg_prompt_tokens"],
                stats["max_prompt_tokens"],
                stats["max_new_tokens"],
                stats["max_num_beams"],
                stats["dtype_name"],
                stats["dtype_bytes"],
                stats["total_vram_gib"],
                stats["parameter_count_billions"],
            )
            with self._state_lock:
                cached = self.auto_batch_size_cache.get(cache_key)
            if cached is not None:
                return self._apply_oom_batch_ceiling(cached)

            resolved = self._estimate_auto_batch_size(stats)
            with self._state_lock:
                cached = self.auto_batch_size_cache.get(cache_key)
                if cached is not None:
                    return self._apply_oom_batch_ceiling(cached)
                self.auto_batch_size_cache[cache_key] = resolved
            resolved = self._apply_oom_batch_ceiling(resolved)
            get_logger().info(
                "auto batch size resolved to %d for %d row(s); prompt_tokens(min/avg/max)=%d/%.1f/%d, "
                "max_new_tokens=%d, max_num_beams=%d, dtype=%s, total_vram_gib=%.1f",
                resolved,
                stats["row_count"],
                stats["min_prompt_tokens"],
                stats["avg_prompt_tokens"],
                stats["max_prompt_tokens"],
                stats["max_new_tokens"],
                stats["max_num_beams"],
                stats["dtype_name"],
                stats["total_vram_gib"],
            )
            return resolved

    def _apply_oom_batch_ceiling(self, batch_size: int) -> int:
        """Cap a resolved batch at the largest size that survived an earlier OOM."""
        with self._state_lock:
            ceiling = self._oom_batch_size_ceiling
        if ceiling is None:
            return batch_size
        return min(batch_size, ceiling)

    def _record_oom_batch_ceiling(self, batch_size: int) -> None:
        """Remember the retry size so later suites start below the OOM threshold."""
        with self._state_lock:
            ceiling = self._oom_batch_size_ceiling
            if ceiling is None or batch_size < ceiling:
                self._oom_batch_size_ceiling = batch_size

    # Cache per-stop-string stopping criteria when the installed transformers build exposes them.
    def _get_stop_criteria(self, stop_strings: list[str]) -> Any | None:
        """Get stop criteria."""
        cache_key = tuple(stop_strings)
        with self._state_lock:
            criteria = self.stop_criteria_cache.get(cache_key)
        if criteria is None:
            criteria = _build_stop_criteria(self.tokenizer, list(cache_key))
            if criteria is None:
                return None
            with self._state_lock:
                cached = self.stop_criteria_cache.get(cache_key)
                if cached is not None:
                    return cached
                self.stop_criteria_cache[cache_key] = criteria
        return criteria

    # Gather the prompt and memory statistics used by the auto batch-size estimator.
    def _batch_size_stats(self, requests: list[GenerationRequest]) -> dict[str, Any]:
        """Implement batch size stats for base transformer session."""
        prompt_lengths = [
            len(request.input_ids)
            if request.input_ids is not None
            else None
            for request in requests
        ]
        if any(length is None for length in prompt_lengths):
            with self._tokenizer_lock:
                rendered_prompts = [
                    self._render_request(request)
                    for request in requests
                    if request.input_ids is None
                ]
                # Keep inline prompt-length estimates on the same token contract as
                # `prepare_requests()` so auto batch sizing does not count an extra
                # BOS or other special tokens that generation will not consume.
                encoded = self.tokenizer(
                    rendered_prompts,
                    add_special_tokens=False,
                    padding=False,
                )
            fallback_lengths = iter(len(token_ids) for token_ids in encoded["input_ids"])
            prompt_lengths = [
                length if length is not None else next(fallback_lengths)
                for length in prompt_lengths
            ]
            del encoded
            del rendered_prompts

        max_new_tokens = max(
            request.max_new_tokens if request.max_new_tokens is not None else self.config.max_new_tokens
            for request in requests
        )
        max_num_beams = max(max(request.num_beams, 1) for request in requests)
        memory_profile = build_memory_profile(
            self.model,
            input_device=self.input_device,
            configured_dtype=self.config.dtype,
        )

        return {
            "row_count": len(requests),
            "min_prompt_tokens": min(prompt_lengths),
            "avg_prompt_tokens": float(mean(prompt_lengths)),
            "max_prompt_tokens": max(prompt_lengths),
            "max_new_tokens": max_new_tokens,
            "max_num_beams": max_num_beams,
            "dtype_name": memory_profile.dtype_name,
            "dtype_bytes": memory_profile.dtype_bytes,
            "total_vram_gib": memory_profile.total_vram_gib,
            "free_vram_gib": memory_profile.free_vram_gib,
            "parameter_count_billions": memory_profile.parameter_count_billions,
            "kv_cache_bytes_per_token": memory_profile.kv_cache_bytes_per_token,
        }

    # Estimate a friendly batch size from prompt lengths and the live memory profile.
    def _estimate_auto_batch_size(self, stats: dict[str, Any]) -> int:
        """Implement estimate auto batch size for base transformer session. Preserve the fallback order expected by the surrounding caller."""
        row_count = stats["row_count"]
        tokens_per_request = (
            stats["avg_prompt_tokens"] + stats["max_new_tokens"]
        ) * max(stats["max_num_beams"], 1)
        if tokens_per_request <= 0:
            return 1

        if self.input_device.type != "cuda":
            raw_batch_size = max(1, int(2048 / tokens_per_request))
            return min(row_count, _friendly_batch_size(raw_batch_size))

        dtype_scale = 2.0 / max(stats["dtype_bytes"], 1)
        total_token_budget = stats["total_vram_gib"] * 2048.0 * dtype_scale

        if stats["free_vram_gib"] > 0.0 and stats["total_vram_gib"] > 0.0:
            free_ratio = min(1.0, stats["free_vram_gib"] / stats["total_vram_gib"])
            total_token_budget *= max(0.35, free_ratio)

        spread_ratio = stats["max_prompt_tokens"] / max(stats["min_prompt_tokens"], 1)
        total_token_budget /= max(1.0, spread_ratio ** 0.25)
        max_from_tokens = max(1, int(total_token_budget / tokens_per_request))

        max_from_vram = row_count
        kv_cache_bytes_per_token = stats["kv_cache_bytes_per_token"]
        if kv_cache_bytes_per_token is not None and stats["total_vram_gib"] > 0.0:
            if stats["free_vram_gib"] > 0.0:
                available_budget_gib = min(
                    stats["total_vram_gib"] * 0.72,
                    stats["free_vram_gib"] * 0.90,
                )
            else:
                available_budget_gib = stats["total_vram_gib"] * 0.50
            request_bytes = (
                (stats["max_prompt_tokens"] + stats["max_new_tokens"])
                * kv_cache_bytes_per_token
                * 3.5
            )
            if request_bytes > 0:
                max_from_vram = max(
                    1,
                    int(gib_to_bytes(available_budget_gib) / request_bytes),
                )

        raw_batch_size = max(1, min(row_count, max_from_tokens, max_from_vram))
        return min(row_count, _friendly_batch_size(raw_batch_size))

    # Run standard `model.generate()` over one or more fixed batches. When the
    # accelerator runs out of memory, halve the batch and retry the same chunk
    # instead of failing the whole suite.
    def _generate_standard(
        self,
        requests: list[GenerationRequest],
        *,
        batch_size: int,
    ) -> list[GenerationOutput]:
        """Generate standard. Keep the nested traversal explicit so ordering and metadata stay aligned."""
        outputs: list[GenerationOutput] = []
        batch_size = max(1, min(int(batch_size), len(requests)))
        start = 0
        retries_left = _AUTO_BATCH_OOM_MAX_RETRIES
        while start < len(requests):
            batch = requests[start : start + batch_size]
            try:
                outputs.extend(self._generate_standard_batch(batch))
            except Exception as exc:
                if not _is_out_of_memory_error(exc) or retries_left <= 0:
                    raise
                smaller_batch_size = _fallback_batch_size(batch_size)
                if smaller_batch_size >= batch_size:
                    raise
                get_logger().warning(
                    "out of memory generating %d request(s); retrying with batch size %d",
                    len(batch),
                    smaller_batch_size,
                )
                _release_accelerator_memory()
                batch_size = smaller_batch_size
                retries_left -= 1
                self._record_oom_batch_ceiling(smaller_batch_size)
                continue
            start += len(batch)
        return outputs

    # Run one fixed batch through `model.generate()` and decode its outputs.
    def _generate_standard_batch(self, batch: list[GenerationRequest]) -> list[GenerationOutput]:
        """Generate standard batch. Keep the nested traversal explicit so ordering and metadata stay aligned."""
        import torch

        outputs: list[GenerationOutput] = []
        rendered_prompts = None
        encoded = None
        generated = None
        try:
            with self._tokenizer_lock:
                rendered_prompts = [self._render_request(request) for request in batch]
                encoded = self._encode_standard_batch(batch)
            encoded = {key: value.to(self.input_device) for key, value in encoded.items()}
            generation_kwargs = self._build_generation_kwargs(batch)
            stopping_criteria = self._build_stopping_criteria(batch)
            if stopping_criteria is not None:
                generation_kwargs["stopping_criteria"] = stopping_criteria

            # Generation may need the session-selected attention backend before calling
            # `model.generate()`, especially after loader compatibility fallbacks.
            with self._generation_attention_context(), torch.inference_mode():
                generated = self.model.generate(**encoded, **generation_kwargs)

            input_length = encoded["input_ids"].shape[1]
            with self._tokenizer_lock:
                for index, token_ids in enumerate(generated):
                    generated_tokens = token_ids[input_length:]
                    text = self.tokenizer.decode(generated_tokens, skip_special_tokens=False)
                    text = _truncate_at_stop(text, batch[index].stop).strip()
                    outputs.append(
                        GenerationOutput(
                            prompt=rendered_prompts[index],
                            text=text,
                            metadata=batch[index].metadata,
                        )
                    )
                    del generated_tokens
        finally:
            if generated is not None:
                del generated
            if encoded is not None:
                del encoded
            if rendered_prompts is not None:
                del rendered_prompts
        return outputs

    # Stream standard generation outputs in submission order while still honoring the continuous API shape.
    def _generate_standard_continuous(
        self,
        requests: Any,
        *,
        batch_size: int,
        stop_event: threading.Event | None = None,
    ) -> Any:
        """Generate standard continuous. Keep the nested traversal explicit so ordering and metadata stay aligned."""
        batch: list[tuple[Any, GenerationRequest]] = []
        for item in requests:
            if stop_event is not None and stop_event.is_set():
                return
            batch.append(item)
            if len(batch) == batch_size:
                if stop_event is not None and stop_event.is_set():
                    return
                outputs = self._generate_standard(
                    [request for _, request in batch],
                    batch_size=len(batch),
                )
                for (request_key, _request), output in zip(batch, outputs, strict=True):
                    if stop_event is not None and stop_event.is_set():
                        return
                    yield request_key, output
                batch = []
        if batch:
            if stop_event is not None and stop_event.is_set():
                return
            outputs = self._generate_standard(
                [request for _, request in batch],
                batch_size=len(batch),
            )
            for (request_key, _request), output in zip(batch, outputs, strict=True):
                if stop_event is not None and stop_event.is_set():
                    return
                yield request_key, output

    # Build the per-batch generation kwargs shared by both transformer engines.
    def _build_generation_kwargs(self, batch: list[GenerationRequest]) -> dict[str, Any]:
        """Build generation kwargs."""
        max_new_tokens = max(
            request.max_new_tokens if request.max_new_tokens is not None else self.config.max_new_tokens
            for request in batch
        )
        num_beams = max(max(request.num_beams, 1) for request in batch)
        do_sample = any(request.do_sample for request in batch)
        generation_kwargs = {
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
            "num_beams": num_beams,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        eos_token_id = self._model_eos_token_id()
        if eos_token_id is not None:
            generation_kwargs["eos_token_id"] = eos_token_id
        if do_sample:
            generation_kwargs.setdefault("temperature", batch[0].temperature)
        else:
            generation_kwargs["temperature"] = 1.0
            generation_kwargs["top_p"] = 1.0
            generation_kwargs.pop("top_k", None)
        return generation_kwargs

    # Model configs may declare multiple EOS ids even when the tokenizer exposes only one primary EOS token.
    def _model_eos_token_id(self) -> Any | None:
        """Resolve EOS ids without discarding model-specific generation terminators."""
        for source in (
            getattr(self.model, "generation_config", None),
            getattr(self.model, "config", None),
            self.tokenizer,
        ):
            eos_token_id = getattr(source, "eos_token_id", None)
            if eos_token_id is not None:
                return eos_token_id
        return None

    # Prefer pretokenized ids when available so repeated prompt encoding stays off the hot path.
    def _encode_standard_batch(self, batch: list[GenerationRequest]) -> dict[str, Any]:
        """Implement encode standard batch for base transformer session."""
        if all(request.input_ids is not None for request in batch):
            return self.tokenizer.pad(
                {"input_ids": [list(request.input_ids) for request in batch]},
                return_tensors="pt",
                padding=True,
            )
        # Mirror `prepare_requests()` so inline generation and pretokenized generation
        # feed the model identical prompt tokens. This keeps HTTP/server-backed
        # sessions from silently prepending tokenizer-specific special tokens.
        return self.tokenizer(
            [self._render_request(request) for request in batch],
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
        )

    # Mirror the active generation kwargs onto a GenerationConfig object when upstream APIs require it.
    def _build_generation_config(self, batch: list[GenerationRequest]) -> Any:
        """Build generation config."""
        from transformers import GenerationConfig

        generation_kwargs = self._build_generation_kwargs(batch)
        model_generation_config = getattr(self.model, "generation_config", None)
        generation_config = (
            deepcopy(model_generation_config)
            if model_generation_config is not None
            else GenerationConfig.from_model_config(self.model.config)
        )
        for key, value in generation_kwargs.items():
            setattr(generation_config, key, value)
        common_stop_strings = _common_stop_strings(batch)
        generation_config.stop_strings = list(common_stop_strings) if common_stop_strings else None
        return generation_config

    # Build batch stopping criteria only when all requests share the same stop strings.
    def _build_stopping_criteria(self, batch: list[GenerationRequest]) -> Any | None:
        """Build stopping criteria."""
        common_stop_strings = _common_stop_strings(batch)
        if not common_stop_strings:
            return None

        criteria = self._get_stop_criteria(common_stop_strings)
        if criteria is None:
            return None

        with suppress(Exception):
            from transformers import StoppingCriteriaList

            return StoppingCriteriaList([criteria])
        return None

    # Tokenize or reuse the ids needed for token-level continuation scoring.
    def _prepare_loglikelihood_request(
        self,
        request: LoglikelihoodRequest,
    ) -> tuple[list[int], list[int], dict[str, Any]]:
        """Prepare loglikelihood request. Preserve the fallback order expected by the surrounding caller."""
        with self._tokenizer_lock:
            if request.context_input_ids is not None:
                prefix_ids = list(request.context_input_ids)
            elif request.context:
                prefix_ids = self._tokenize_loglikelihood_context(request.context)
            else:
                prefix_ids = []

            if request.continuation_input_ids is not None:
                target_ids = list(request.continuation_input_ids)
            elif request.continuation:
                target_ids = self.tokenizer(
                    request.continuation,
                    add_special_tokens=False,
                )["input_ids"]
            else:
                target_ids = []

        if not target_ids:
            raise ValueError("loglikelihood requests must provide a non-empty continuation")
        return list(prefix_ids), list(target_ids), dict(request.metadata)

    # Use tokenizer defaults for scored contexts while avoiding a doubled BOS prefix.
    def _tokenize_loglikelihood_context(self, text: str) -> list[int]:
        """Implement tokenize loglikelihood context for base transformer session."""
        tokenizer_kwargs: dict[str, Any] = {}
        prefix_text = self._decoded_prefix_token_text()
        if prefix_text and text.startswith(prefix_text):
            tokenizer_kwargs["add_special_tokens"] = False
        return list(self.tokenizer(text, **tokenizer_kwargs)["input_ids"])

    # Reuse the auto batch heuristic by mapping scored tokens onto zero-generation requests.
    def _resolve_scoring_batch_size(
        self,
        requests: list[tuple[list[int], list[int], dict[str, Any]]],
    ) -> int:
        """Resolve scoring batch size."""
        batch_requests = [
            GenerationRequest(
                rendered_prompt="",
                input_ids=prefix_ids + target_ids,
                max_new_tokens=0,
            )
            for prefix_ids, target_ids, _metadata in requests
        ]
        return self.resolve_batch_size(batch_requests)

    # Split long scored continuations into model-sized windows while preserving trailing context.
    def _build_loglikelihood_chunks(
        self,
        *,
        request_index: int,
        prefix_ids: list[int],
        target_ids: list[int],
        metadata: dict[str, Any],
    ) -> list[_ScoringChunk]:
        """Build loglikelihood chunks."""
        max_input_length = self._max_scoring_input_length()
        # Decoder-only scoring can carry one extra request token because the model input drops the
        # final token while still predicting the full continuation span in that window.
        max_scored_window = max_input_length + 1
        history_ids = list(prefix_ids)
        if not history_ids:
            history_ids = [self._prefix_token_id()]

        chunks: list[_ScoringChunk] = []
        cursor = 0
        while cursor < len(target_ids):
            remaining = len(target_ids) - cursor
            target_count = min(remaining, max_input_length)
            context_count = min(len(history_ids), max_scored_window - target_count)
            if context_count <= 0:
                raise ValueError("model context window is too small to score continuation tokens")

            context_ids = history_ids[-context_count:]
            continuation_slice = target_ids[cursor : cursor + target_count]
            chunks.append(
                _ScoringChunk(
                    request_index=request_index,
                    input_ids=context_ids + continuation_slice,
                    score_start=len(context_ids),
                    score_count=len(continuation_slice),
                    metadata=dict(metadata),
                )
            )
            history_ids.extend(continuation_slice)
            cursor += target_count
        return chunks

    # Expand one rolling-perplexity request into disjoint token windows.
    def _rolling_loglikelihood_windows(
        self,
        token_list: list[int],
    ) -> Any:
        """Implement rolling loglikelihood windows for base transformer session."""
        if not token_list:
            return

        max_seq_len = self._max_scoring_input_length()
        prefix_token = self._prefix_token_id()
        pred_len = max_seq_len
        predicted = 0

        first_seq_len = min(max_seq_len, len(token_list))
        first_window = (
            [prefix_token] + token_list[: first_seq_len - 1],
            token_list[:first_seq_len],
        )
        yield self._make_disjoint_window(first_window)
        predicted += first_seq_len

        while predicted < len(token_list):
            window_pred_len = min(len(token_list) - predicted, pred_len)
            window_end = predicted + window_pred_len
            window = (
                token_list[window_end - max_seq_len - 1 : window_end - 1],
                token_list[window_end - window_pred_len : window_end],
            )
            yield self._make_disjoint_window(window)
            predicted += window_pred_len

    # Trim overlapping context tokens because the scorer already conditions continuation tokens on their prefix.
    def _make_disjoint_window(
        self,
        pair: tuple[list[int], list[int]],
    ) -> tuple[list[int], list[int]]:
        """Make disjoint window."""
        context_ids, continuation_ids = pair
        return context_ids[: len(context_ids) - (len(continuation_ids) - 1)], continuation_ids

    # Run padded forwards over chunk batches and gather the exact token log-probs being evaluated.
    def _score_chunks(
        self,
        chunks: list[_ScoringChunk],
        *,
        batch_size: int,
    ) -> list[LoglikelihoodOutput]:
        """Score chunks. Keep the nested traversal explicit so ordering and metadata stay aligned."""
        import torch

        scored_chunks: list[LoglikelihoodOutput] = []
        if not chunks:
            return scored_chunks

        progress_disabled = bool(
            chunks[0].metadata.get(_LOGLIKELIHOOD_DISABLE_CHUNK_PROGRESS_METADATA_KEY)
        )
        score_bar = None
        if not progress_disabled:
            progress_title = (
                loglikelihood_progress_title(chunks[0].metadata) or "loglikelihood: scoring continuations"
            )
            total_batches = (len(chunks) + batch_size - 1) // batch_size
            score_bar = manual_progress(
                len(chunks),
                title=progress_title,
                subtitle=f"batch_size={batch_size}",
            )
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            if score_bar is not None:
                batch_index = (start // batch_size) + 1
                score_bar.subtitle(f"batch={batch_index}/{total_batches} batch_size={batch_size}")

            # Multiple-choice suites commonly submit one-token continuations for
            # the same context (for example, `` A``, `` B``, `` C``, `` D`` in
            # MMLU).  The ordinary path below appends each candidate token and
            # re-runs the complete decoder prefill for every choice.  When a
            # scoring batch contains duplicate prefixes, run each prefix once
            # and gather all candidate logits from its final position.  This is
            # exact for causal models: the logit at the last context token is
            # the next-token distribution used to score every one-token
            # continuation.  Keep the optimization narrowly guarded so
            # multi-token and non-identical requests retain the established
            # token-by-token semantics.
            pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_token_id is None:
                pad_token_id = self._prefix_token_id()
            choice_groups: dict[tuple[int, ...], list[tuple[int, _ScoringChunk]]] = {}
            if batch and all(
                chunk.score_count == 1 and chunk.score_start == len(chunk.input_ids) - 1
                for chunk in batch
            ):
                for batch_index, chunk in enumerate(batch):
                    prefix = tuple(chunk.input_ids[: chunk.score_start])
                    choice_groups.setdefault(prefix, []).append((batch_index, chunk))
            if choice_groups and len(choice_groups) < len(batch):
                self._prewarm_loglikelihood_prefix_cache_for_batch(
                    choice_groups,
                    pad_token_id=int(pad_token_id),
                )
                cached_choice_outputs = self._score_one_token_choice_prefix_cache_partitioned(
                    batch,
                    choice_groups=choice_groups,
                    pad_token_id=int(pad_token_id),
                )
                if cached_choice_outputs is not None:
                    scored_chunks.extend(cached_choice_outputs)
                    continue
                encoded = None
                logits = None
                try:
                    prefixes = list(choice_groups)
                    padded_length = max(len(prefix) for prefix in prefixes)
                    padded_rows = [
                        list(prefix) + ([int(pad_token_id)] * (padded_length - len(prefix)))
                        for prefix in prefixes
                    ]
                    encoded = {
                        "input_ids": torch.tensor(
                            padded_rows,
                            dtype=torch.long,
                            device=self.input_device,
                        )
                    }
                    with self._scoring_attention_context():
                        with torch.inference_mode():
                            outputs = self.model(**encoded)
                    logits = outputs.logits
                    context_lengths = torch.tensor(
                        [len(prefix) for prefix in prefixes],
                        dtype=torch.long,
                        device=logits.device,
                    )
                    row_indices = torch.arange(
                        len(prefixes),
                        dtype=torch.long,
                        device=logits.device,
                    )
                    final_logits = logits[row_indices, context_lengths - 1, :]
                    final_log_probs = torch.log_softmax(final_logits, dim=-1)
                    final_greedy = final_logits.argmax(dim=-1)
                    # One packed D2H transfer for the reduced choice rows,
                    # matching the no-sync reduction policy of the normal path.
                    packed_rows: list[torch.Tensor] = []
                    for group_index, prefix in enumerate(prefixes):
                        for _batch_index, chunk in choice_groups[prefix]:
                            target = int(chunk.input_ids[chunk.score_start])
                            packed_rows.append(
                                torch.stack(
                                    (
                                        final_log_probs[group_index, target],
                                        (final_greedy[group_index] == target).to(final_log_probs.dtype),
                                    )
                                )
                            )
                    host_rows = torch.stack(packed_rows).detach().cpu().tolist()
                    # Restore the original batch order; choice_groups is keyed
                    # by prefix for the compact forward, not request ordering.
                    output_by_batch_index: dict[int, tuple[float, bool]] = {}
                    packed_cursor = 0
                    for prefix in prefixes:
                        for batch_index, _chunk in choice_groups[prefix]:
                            logprob, is_greedy = host_rows[packed_cursor]
                            output_by_batch_index[batch_index] = (float(logprob), bool(is_greedy))
                            packed_cursor += 1
                    for batch_index, chunk in enumerate(batch):
                        logprob, is_greedy = output_by_batch_index[batch_index]
                        scored_chunks.append(
                            LoglikelihoodOutput(
                                logprob=logprob,
                                is_greedy=is_greedy,
                                token_count=1,
                                metadata=dict(chunk.metadata),
                            )
                        )
                        if score_bar is not None:
                            score_bar.next().draw()
                finally:
                    if logits is not None:
                        del logits
                    if encoded is not None:
                        del encoded
                continue
            encoded = None
            logits = None
            try:
                pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
                if pad_token_id is None:
                    pad_token_id = self._prefix_token_id()
                padded_length = max(len(chunk.input_ids) for chunk in batch)
                padded_rows = [
                    list(chunk.input_ids) + ([int(pad_token_id)] * (padded_length - len(chunk.input_ids)))
                    for chunk in batch
                ]
                encoded = {
                    "input_ids": torch.tensor(
                        padded_rows,
                        dtype=torch.long,
                        device=self.input_device,
                    )
                }
                # Single-request scoring chunks only consume logits from the final continuation
                # window, so ask modern transformers models to skip the unused prefix logits.
                logits_to_keep = batch[0].score_count + 1 if len(batch) == 1 else None

                with self._scoring_attention_context():
                    with torch.inference_mode():
                        model_kwargs = {"input_ids": encoded["input_ids"]}
                        if logits_to_keep is not None:
                            model_kwargs["logits_to_keep"] = logits_to_keep
                        try:
                            outputs = self.model(**model_kwargs)
                        except TypeError as exc:
                            if logits_to_keep is None or "logits_to_keep" not in str(exc):
                                raise
                            model_kwargs.pop("logits_to_keep", None)
                            logits_to_keep = None
                            outputs = self.model(**model_kwargs)
                logits = outputs.logits
                if logits_to_keep is not None:
                    shift_log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
                    shift_labels = encoded["input_ids"][:, -batch[0].score_count :]
                else:
                    shift_log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
                    shift_labels = encoded["input_ids"][:, 1:]

                # Keep reductions and greedy checks on device until every row in
                # this forward has been assembled.  ``Tensor.item()`` and
                # ``torch.equal()`` both synchronize CUDA streams, so doing
                # either inside this loop serializes continuous scoring one
                # continuation at a time.
                batch_logprobs: list[Any] = []
                batch_greedy: list[Any] = []
                for row_index, chunk in enumerate(batch):
                    if logits_to_keep is not None:
                        # `logits_to_keep` returns only the tail window logits, so absolute
                        # sequence offsets no longer apply for slicing.
                        sample_log_probs = shift_log_probs[row_index, -chunk.score_count :, :]
                        sample_targets = shift_labels[row_index, -chunk.score_count :]
                    else:
                        target_start = chunk.score_start
                        shift_start = target_start - 1
                        shift_end = shift_start + chunk.score_count
                        sample_log_probs = shift_log_probs[row_index, shift_start:shift_end, :]
                        sample_targets = shift_labels[row_index, shift_start:shift_end]
                    gathered = sample_log_probs.gather(-1, sample_targets.unsqueeze(-1)).squeeze(-1)
                    greedy_tokens = sample_log_probs.argmax(dim=-1)

                    batch_logprobs.append(gathered.sum())
                    batch_greedy.append(torch.all(greedy_tokens == sample_targets))

                # Preserve the original reduction dtype while packing the bool
                # flag into the same transfer.  This is one synchronization and
                # one contiguous D2H copy per forward batch rather than one per
                # scored continuation.
                packed = torch.stack(
                    [
                        torch.stack(batch_logprobs),
                        torch.stack(batch_greedy).to(dtype=batch_logprobs[0].dtype),
                    ],
                    dim=1,
                )
                host_rows = packed.detach().cpu().tolist()
                for chunk, (logprob, is_greedy) in zip(batch, host_rows, strict=True):
                    scored_chunks.append(
                        LoglikelihoodOutput(
                            logprob=float(logprob),
                            is_greedy=bool(is_greedy),
                            token_count=chunk.score_count,
                            metadata=dict(chunk.metadata),
                        )
                    )
                    if score_bar is not None:
                        score_bar.next().draw()
            finally:
                if logits is not None:
                    del logits
                if encoded is not None:
                    del encoded
        return scored_chunks

    # Reuse one long prefix KV prefill for a batch of divergent one-token choices. This is kept
    # separate from the exact-prefix choice deduplication above: MMLU questions share a subject
    # few-shot prefix, but their full contexts are different. The cache is enabled by default for
    # transformer sessions and remains narrowly guarded; callers can disable it when a custom
    # model wrapper does not support cache-enabled prefix forwards.
    def _score_one_token_choice_prefix_cache(
        self,
        batch: list[_ScoringChunk],
        *,
        choice_groups: dict[tuple[int, ...], list[tuple[int, _ScoringChunk]]],
        pad_token_id: int,
    ) -> list[LoglikelihoodOutput] | None:
        """Score one-token choices through a shared prefix KV cache when the batch is cacheable."""
        import torch

        if not self._loglikelihood_prefix_cache_enabled() or not choice_groups:
            return None

        min_tokens = self._loglikelihood_prefix_cache_min_tokens()
        contexts = list(choice_groups)
        if not contexts or any(len(context) <= min_tokens for context in contexts):
            return None

        # Use a fixed prefix length so the same cache key remains discoverable when a subject
        # crosses a scoring-batch boundary. The prompt construction is responsible for making
        # this prefix identical; unrelated batches simply fall back to the established scorer.
        prefix_keys = {tuple(context[:min_tokens]) for context in contexts}
        if len(prefix_keys) != 1:
            return None
        prefix_key = next(iter(prefix_keys))
        suffixes = [context[min_tokens:] for context in contexts]
        if any(not suffix for suffix in suffixes):
            return None

        try:
            prefix_cache = self._get_loglikelihood_prefix_cache(
                prefix_key,
                prefix_token_id=pad_token_id,
            )
            if prefix_cache is None:
                prefix_ids = torch.tensor(
                    [list(prefix_key)],
                    dtype=torch.long,
                    device=self.input_device,
                )
                with self._scoring_attention_context(), torch.inference_mode():
                    prefix_outputs = self.model(
                        input_ids=prefix_ids,
                        use_cache=True,
                    )
                prefix_cache = getattr(prefix_outputs, "past_key_values", None)
                if prefix_cache is None:
                    self._disable_loglikelihood_prefix_cache(
                        "model did not return past_key_values for a cache-enabled prefill"
                    )
                    return None
                self._put_loglikelihood_prefix_cache(prefix_key, prefix_cache)
                self._loglikelihood_prefix_cache_misses += 1
            else:
                self._loglikelihood_prefix_cache_hits += 1

            max_suffix_length = max(len(suffix) for suffix in suffixes)
            suffix_rows = [
                list(suffix) + [pad_token_id] * (max_suffix_length - len(suffix))
                for suffix in suffixes
            ]
            suffix_ids = torch.tensor(
                suffix_rows,
                dtype=torch.long,
                device=self.input_device,
            )
            branch_cache = self._repeat_loglikelihood_cache(deepcopy(prefix_cache), len(suffixes))
            if branch_cache is None:
                self._disable_loglikelihood_prefix_cache(
                    "past_key_values does not support batch cache expansion"
                )
                return None
            with self._scoring_attention_context(), torch.inference_mode():
                outputs = self.model(
                    input_ids=suffix_ids,
                    past_key_values=branch_cache,
                    use_cache=True,
                )
            logits = outputs.logits
            row_indices = torch.arange(
                len(suffixes),
                dtype=torch.long,
                device=logits.device,
            )
            final_positions = torch.tensor(
                [len(suffix) - 1 for suffix in suffixes],
                dtype=torch.long,
                device=logits.device,
            )
            final_logits = logits[row_indices, final_positions, :]
            final_log_probs = torch.log_softmax(final_logits, dim=-1)
            final_greedy = final_logits.argmax(dim=-1)

            packed_rows: list[torch.Tensor] = []
            output_indices: list[int] = []
            for group_index, context in enumerate(contexts):
                for batch_index, chunk in choice_groups[context]:
                    target = int(chunk.input_ids[chunk.score_start])
                    packed_rows.append(
                        torch.stack(
                            (
                                final_log_probs[group_index, target],
                                (final_greedy[group_index] == target).to(final_log_probs.dtype),
                            )
                        )
                    )
                    output_indices.append(batch_index)
            host_rows = torch.stack(packed_rows).detach().cpu().tolist()
            output_by_batch_index: dict[int, LoglikelihoodOutput] = {}
            for batch_index, (logprob, is_greedy) in zip(output_indices, host_rows, strict=True):
                chunk = batch[batch_index]
                output_by_batch_index[batch_index] = LoglikelihoodOutput(
                    logprob=float(logprob),
                    is_greedy=bool(is_greedy),
                    token_count=1,
                    metadata=dict(chunk.metadata),
                )
            self._report_loglikelihood_prefix_cache_once()
            return [output_by_batch_index[index] for index in range(len(batch))]
        except (TypeError, AttributeError, NotImplementedError) as exc:
            self._disable_loglikelihood_prefix_cache(str(exc))
            return None
        except RuntimeError as exc:
            if not _is_recoverable_cache_runtime_error(exc):
                raise
            self._disable_loglikelihood_prefix_cache(str(exc))
            return None

    # Partition mixed-task scoring batches by their fixed shared-prefix key. MMLU rows are
    # subject-contiguous in the source dataset, but a batch can straddle two subjects; optimizing
    # the eligible buckets independently keeps the remaining contexts on the exact old path.
    def _score_one_token_choice_prefix_cache_partitioned(
        self,
        batch: list[_ScoringChunk],
        *,
        choice_groups: dict[tuple[int, ...], list[tuple[int, _ScoringChunk]]],
        pad_token_id: int,
    ) -> list[LoglikelihoodOutput] | None:
        """Score cacheable prefix buckets and fall back for ineligible contexts."""
        if not self._loglikelihood_prefix_cache_enabled() or not choice_groups:
            return None
        min_tokens = self._loglikelihood_prefix_cache_min_tokens()
        buckets: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for context in choice_groups:
            if len(context) <= min_tokens:
                continue
            key = tuple(context[:min_tokens])
            buckets.setdefault(key, []).append(context)

        optimized_by_batch_index: dict[int, LoglikelihoodOutput] = {}
        for contexts in buckets.values():
            # A cache hit can make a singleton worthwhile after a prior batch populated it; a
            # cache miss is intentionally deferred until at least two divergent contexts share it.
            if len(contexts) == 1 and (
                self._get_loglikelihood_prefix_cache(
                    contexts[0][:min_tokens],
                    prefix_token_id=pad_token_id,
                )
                is None
            ):
                continue
            local_indices = [
                batch_index
                for context in contexts
                for batch_index, _chunk in choice_groups[context]
            ]
            local_index_by_global = {
                global_index: local_index for local_index, global_index in enumerate(local_indices)
            }
            local_batch = [batch[index] for index in local_indices]
            local_groups = {
                context: [
                    (local_index_by_global[batch_index], chunk)
                    for batch_index, chunk in choice_groups[context]
                ]
                for context in contexts
            }
            local_outputs = self._score_one_token_choice_prefix_cache(
                local_batch,
                choice_groups=local_groups,
                pad_token_id=pad_token_id,
            )
            if local_outputs is None:
                continue
            for local_index, output in enumerate(local_outputs):
                optimized_by_batch_index[local_indices[local_index]] = output

        if not optimized_by_batch_index:
            return None

        remaining_indices = [
            index for index in range(len(batch)) if index not in optimized_by_batch_index
        ]
        fallback_by_batch_index: dict[int, LoglikelihoodOutput] = {}
        if remaining_indices:
            remaining_batch = [batch[index] for index in remaining_indices]
            fallback_outputs = self._score_chunks(
                remaining_batch,
                batch_size=max(len(remaining_batch), 1),
            )
            for local_index, output in enumerate(fallback_outputs):
                fallback_by_batch_index[remaining_indices[local_index]] = output

        ordered_outputs: list[LoglikelihoodOutput] = []
        for index in range(len(batch)):
            output = optimized_by_batch_index.get(index)
            if output is None:
                output = fallback_by_batch_index[index]
            ordered_outputs.append(output)
        return ordered_outputs

    def _loglikelihood_prefix_cache_enabled(self) -> bool:
        """Return whether scorer-side prefix KV reuse was explicitly requested."""
        return bool(
            getattr(self.config, "loglikelihood_prefix_cache", False)
            and not self._loglikelihood_prefix_cache_disabled
            and self._loglikelihood_prefix_cache_max_entries() > 0
        )

    def _loglikelihood_prefix_cache_prewarm_enabled(self) -> bool:
        """Return whether eligible shared prefixes should be filled before scoring."""
        return bool(
            self._loglikelihood_prefix_cache_enabled()
            and getattr(self.config, "loglikelihood_prefix_cache_prewarm", False)
        )

    def _release_loglikelihood_prefix_cache_after_call(self) -> None:
        """Drop scorer-side KV entries when one loglikelihood request lifecycle ends."""
        if not self._loglikelihood_prefix_cache_enabled() and not self._loglikelihood_prefix_cache:
            return
        try:
            release_after_call = bool(
                getattr(self.config, "loglikelihood_prefix_cache_release_after_group", True)
            )
        except (TypeError, ValueError):
            release_after_call = True
        if release_after_call:
            self.release_loglikelihood_prefix_cache()

    def _loglikelihood_prefix_cache_prewarm_batch_size(self) -> int:
        """Resolve the bounded number of distinct prefixes in one prefill forward."""
        try:
            return max(
                int(getattr(self.config, "loglikelihood_prefix_cache_prewarm_batch_size", 32)),
                1,
            )
        except (TypeError, ValueError):
            return 32

    def _prewarm_loglikelihood_prefix_cache_for_batch(
        self,
        choice_groups: dict[tuple[int, ...], list[tuple[int, _ScoringChunk]]],
        *,
        pad_token_id: int,
    ) -> None:
        """Prefill one shared prefix per eligible choice batch before suffix scoring.

        Multiple-choice rows are grouped by their fixed token prefix rather than by answer
        label. A prefix is worth prewarming only when at least two distinct question contexts
        in the current batch share it; a singleton would pay a prefill without avoiding any
        subsequent work. The scoring path then observes a cache hit for every eligible lookup,
        while the compulsory model prefill is reported separately as a warmup miss.
        """
        if not self._loglikelihood_prefix_cache_prewarm_enabled() or not choice_groups:
            return

        min_tokens = self._loglikelihood_prefix_cache_min_tokens()
        prefix_contexts: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
        for context in choice_groups:
            if len(context) <= min_tokens:
                continue
            prefix_key = tuple(context[:min_tokens])
            prefix_contexts.setdefault(prefix_key, set()).add(context)

        eligible_prefixes = [
            prefix_key
            for prefix_key, contexts in prefix_contexts.items()
            if len(contexts) >= 2
        ]
        if not eligible_prefixes:
            return
        max_entries = self._loglikelihood_prefix_cache_max_entries()
        # Never prefill more entries than the LRU can retain. Otherwise early prefixes would be
        # evicted before this scoring batch consumes them, turning the prewarm into wasted work.
        eligible_prefixes = eligible_prefixes[:max_entries]
        self._loglikelihood_prefix_cache_warmup_prefixes += len(eligible_prefixes)

        import torch

        missing_prefixes: list[tuple[int, ...]] = []
        for prefix_key in eligible_prefixes:
            cached = self._get_loglikelihood_prefix_cache(
                prefix_key,
                prefix_token_id=pad_token_id,
            )
            if cached is None:
                missing_prefixes.append(prefix_key)
            else:
                self._loglikelihood_prefix_cache_warmup_hits += 1

        if not missing_prefixes:
            return

        batch_size = min(
            self._loglikelihood_prefix_cache_prewarm_batch_size(),
            max_entries,
        )
        for start in range(0, len(missing_prefixes), batch_size):
            prefix_batch = missing_prefixes[start : start + batch_size]
            try:
                prefix_ids = torch.tensor(
                    [list(prefix_key) for prefix_key in prefix_batch],
                    dtype=torch.long,
                    device=self.input_device,
                )
                with self._scoring_attention_context(), torch.inference_mode():
                    prefix_outputs = self.model(
                        input_ids=prefix_ids,
                        use_cache=True,
                    )
                prefix_cache = getattr(prefix_outputs, "past_key_values", None)
                if prefix_cache is None:
                    self._disable_loglikelihood_prefix_cache(
                        "model did not return past_key_values for a cache-enabled prefill"
                    )
                    return
                for index, prefix_key in enumerate(prefix_batch):
                    selected_cache = (
                        prefix_cache
                        if len(prefix_batch) == 1
                        else self._select_loglikelihood_cache_row(prefix_cache, index)
                    )
                    if selected_cache is None:
                        # Unknown cache wrappers may not expose per-layer tensors. Preserve the
                        # optimization by retrying this chunk as independent one-prefix forwards
                        # rather than disabling caching for the whole session.
                        for fallback_prefix_key in prefix_batch:
                            self._prefill_loglikelihood_prefix(fallback_prefix_key)
                        self._loglikelihood_prefix_cache_warmup_batches += 1 + len(prefix_batch)
                        self._loglikelihood_prefix_cache_warmup_misses += len(prefix_batch)
                        break
                    self._put_loglikelihood_prefix_cache(prefix_key, selected_cache)
                else:
                    self._loglikelihood_prefix_cache_warmup_batches += 1
                    self._loglikelihood_prefix_cache_warmup_misses += len(prefix_batch)
            except (TypeError, AttributeError, NotImplementedError) as exc:
                self._disable_loglikelihood_prefix_cache(str(exc))
                return
            except RuntimeError as exc:
                if not _is_recoverable_cache_runtime_error(exc):
                    raise
                self._disable_loglikelihood_prefix_cache(str(exc))
                return

    def _prefill_loglikelihood_prefix(self, prefix_key: tuple[int, ...]) -> None:
        """Prefill one prefix for cache wrappers that cannot split a batched result."""
        import torch

        prefix_ids = torch.tensor(
            [list(prefix_key)],
            dtype=torch.long,
            device=self.input_device,
        )
        with self._scoring_attention_context(), torch.inference_mode():
            prefix_outputs = self.model(
                input_ids=prefix_ids,
                use_cache=True,
            )
        prefix_cache = getattr(prefix_outputs, "past_key_values", None)
        if prefix_cache is None:
            raise TypeError("model did not return past_key_values for a cache-enabled prefill")
        self._put_loglikelihood_prefix_cache(prefix_key, prefix_cache)

    def _select_loglikelihood_cache_row(self, cache: Any, index: int) -> Any | None:
        """Extract one independent batch row from a prefetched KV cache."""
        import torch

        selected = deepcopy(cache)
        # Native HF caches may shard/offload layers independently. Build one index on each
        # key/value tensor's device instead of passing a single input-device index to all layers.
        layers = getattr(selected, "layers", None)
        if layers is not None:
            if not layers:
                return selected
            for layer in layers:
                keys = getattr(layer, "keys", None)
                values = getattr(layer, "values", None)
                if keys is None or values is None:
                    return None
                key_indices = torch.tensor([index], dtype=torch.long, device=keys.device)
                value_indices = torch.tensor([index], dtype=torch.long, device=values.device)
                layer.keys = keys.index_select(0, key_indices)
                layer.values = values.index_select(0, value_indices)
            return selected

        # Older wrappers expose separate key/value lists rather than ``layers``.
        key_cache = getattr(selected, "key_cache", None)
        value_cache = getattr(selected, "value_cache", None)
        if isinstance(key_cache, (tuple, list)) and isinstance(value_cache, (tuple, list)):
            if len(key_cache) != len(value_cache):
                return None
            selected_keys = []
            selected_values = []
            for keys, values in zip(key_cache, value_cache, strict=True):
                if keys is None or values is None:
                    return None
                key_indices = torch.tensor([index], dtype=torch.long, device=keys.device)
                value_indices = torch.tensor([index], dtype=torch.long, device=values.device)
                selected_keys.append(keys.index_select(0, key_indices))
                selected_values.append(values.index_select(0, value_indices))
            selected.key_cache = (
                tuple(selected_keys) if isinstance(key_cache, tuple) else selected_keys
            )
            selected.value_cache = (
                tuple(selected_values) if isinstance(value_cache, tuple) else selected_values
            )
            return selected

        # Unknown cache wrappers are handled by the caller's unbatched-prefill fallback. Avoid
        # invoking a selector that may internally broadcast one index tensor across devices.
        if isinstance(selected, (tuple, list)):
            selected_layers = []
            for layer in selected:
                if not isinstance(layer, (tuple, list)) or len(layer) < 2:
                    return None
                tensors = []
                for tensor in layer[:2]:
                    if not hasattr(tensor, "index_select"):
                        return None
                    indices = torch.tensor([index], dtype=torch.long, device=tensor.device)
                    tensors.append(tensor.index_select(0, indices))
                selected_layers.append(
                    tuple(tensors) + tuple(layer[2:])
                )
            return tuple(selected_layers) if isinstance(selected, tuple) else selected_layers
        return None

    def _loglikelihood_prefix_cache_min_tokens(self) -> int:
        """Resolve the minimum prefix length that justifies a second prefill."""
        try:
            return max(int(getattr(self.config, "loglikelihood_prefix_cache_min_tokens", 256)), 1)
        except (TypeError, ValueError):
            return 256

    def _loglikelihood_prefix_cache_max_entries(self) -> int:
        """Resolve the bounded GPU cache capacity."""
        try:
            return max(int(getattr(self.config, "loglikelihood_prefix_cache_max_entries", 32)), 0)
        except (TypeError, ValueError):
            return 32

    def _get_loglikelihood_prefix_cache(
        self,
        prefix_key: tuple[int, ...],
        *,
        prefix_token_id: int,
    ) -> Any | None:
        """Look up one prefix cache and retain it as the most recently used entry."""
        del prefix_token_id  # Reserved for future cache-key validation across tokenizer changes.
        with self._state_lock:
            cached = self._loglikelihood_prefix_cache.get(prefix_key)
            if cached is not None:
                self._loglikelihood_prefix_cache.move_to_end(prefix_key)
            return cached

    def _put_loglikelihood_prefix_cache(self, prefix_key: tuple[int, ...], prefix_cache: Any) -> None:
        """Insert one prefix cache and evict the oldest entry before GPU memory grows unbounded."""
        with self._state_lock:
            self._loglikelihood_prefix_cache[prefix_key] = prefix_cache
            self._loglikelihood_prefix_cache.move_to_end(prefix_key)
            max_entries = self._loglikelihood_prefix_cache_max_entries()
            while len(self._loglikelihood_prefix_cache) > max_entries:
                self._loglikelihood_prefix_cache.popitem(last=False)

    def release_loglikelihood_prefix_cache(
        self,
        prefix_keys: list[tuple[int, ...]] | tuple[tuple[int, ...], ...] | None = None,
    ) -> int:
        """Release scorer prefix KV entries whose request group has completed.

        Dropping the Python references releases the underlying device tensors when no temporary
        suffix branch still owns them. The CUDA allocator may retain freed blocks for reuse, so
        this deliberately avoids an implicit ``empty_cache`` synchronization in the hot path.
        """
        with self._state_lock:
            if prefix_keys is None:
                released = len(self._loglikelihood_prefix_cache)
                self._loglikelihood_prefix_cache.clear()
            else:
                released = 0
                for prefix_key in prefix_keys:
                    if self._loglikelihood_prefix_cache.pop(tuple(prefix_key), None) is not None:
                        released += 1
            self._loglikelihood_prefix_cache_release_calls += 1
            self._loglikelihood_prefix_cache_released_prefixes += released
            return released

    def _repeat_loglikelihood_cache(self, cache: Any, repeats: int) -> Any | None:
        """Expand one prefix cache for a divergent suffix batch without mutating the stored entry."""
        repeat_interleave = getattr(cache, "batch_repeat_interleave", None)
        if callable(repeat_interleave):
            repeat_interleave(repeats)
            return cache
        if isinstance(cache, (tuple, list)):
            # Support legacy Transformers tuple caches used by older model wrappers.
            repeated_layers = []
            for layer in cache:
                if not isinstance(layer, (tuple, list)) or len(layer) < 2:
                    return None
                for tensor in layer[:2]:
                    if not hasattr(tensor, "repeat_interleave"):
                        return None
                repeated_layers.append(
                    tuple(tensor.repeat_interleave(repeats, dim=0) for tensor in layer[:2])
                    + tuple(layer[2:])
                )
            return tuple(repeated_layers) if isinstance(cache, tuple) else repeated_layers
        return None

    def _disable_loglikelihood_prefix_cache(self, reason: str) -> None:
        """Disable the optional optimization after a model-specific cache incompatibility."""
        if self._loglikelihood_prefix_cache_disabled:
            return
        self._loglikelihood_prefix_cache_disabled = True
        get_logger().warning(
            "disabling loglikelihood prefix KV cache after model incompatibility: %s",
            reason,
        )

    def _report_loglikelihood_prefix_cache_once(self) -> None:
        """Emit one auditable hit/miss report after the first successful cached scoring batch."""
        if self._loglikelihood_prefix_cache_reported:
            return
        self._loglikelihood_prefix_cache_reported = True
        total = self._loglikelihood_prefix_cache_hits + self._loglikelihood_prefix_cache_misses
        hit_rate = self._loglikelihood_prefix_cache_hits / total if total else 0.0
        get_logger().info(
            "loglikelihood prefix KV cache active: hits=%d misses=%d hit_rate=%.1f%% "
            "warmup_hits=%d warmup_misses=%d steady_state_hit_rate=%.1f%% entries=%d",
            self._loglikelihood_prefix_cache_hits,
            self._loglikelihood_prefix_cache_misses,
            hit_rate * 100.0,
            self._loglikelihood_prefix_cache_warmup_hits,
            self._loglikelihood_prefix_cache_warmup_misses,
            hit_rate * 100.0,
            len(self._loglikelihood_prefix_cache),
        )

    def loglikelihood_prefix_cache_stats(self) -> dict[str, int | float]:
        """Return scorer-side prefix KV cache counters for benchmark telemetry."""
        lookups = self._loglikelihood_prefix_cache_hits + self._loglikelihood_prefix_cache_misses
        warmup_lookups = (
            self._loglikelihood_prefix_cache_warmup_hits
            + self._loglikelihood_prefix_cache_warmup_misses
        )
        return {
            "hits": self._loglikelihood_prefix_cache_hits,
            "misses": self._loglikelihood_prefix_cache_misses,
            "lookups": lookups,
            "hit_rate": self._loglikelihood_prefix_cache_hits / lookups if lookups else 0.0,
            "warmup_hits": self._loglikelihood_prefix_cache_warmup_hits,
            "warmup_misses": self._loglikelihood_prefix_cache_warmup_misses,
            "warmup_lookups": warmup_lookups,
            "warmup_hit_rate": (
                self._loglikelihood_prefix_cache_warmup_hits / warmup_lookups
                if warmup_lookups
                else 0.0
            ),
            "steady_state_hits": self._loglikelihood_prefix_cache_hits,
            "steady_state_misses": self._loglikelihood_prefix_cache_misses,
            "steady_state_lookups": lookups,
            "steady_state_hit_rate": (
                self._loglikelihood_prefix_cache_hits / lookups if lookups else 0.0
            ),
            "warmup_batches": self._loglikelihood_prefix_cache_warmup_batches,
            "warmup_prefixes": self._loglikelihood_prefix_cache_warmup_prefixes,
            "released_prefixes": self._loglikelihood_prefix_cache_released_prefixes,
            "release_calls": self._loglikelihood_prefix_cache_release_calls,
            "entries": len(self._loglikelihood_prefix_cache),
        }

    # Reuse the shared chunk scorer for both eager and continuous log-likelihood submission paths.
    def _score_prepared_loglikelihood_requests(
        self,
        prepared_requests: list[tuple[list[int], list[int], dict[str, Any]]],
        *,
        batch_size: int,
    ) -> list[LoglikelihoodOutput]:
        """Score prepared loglikelihood requests. Keep the scoring path explicit so benchmark-specific behavior stays auditable."""
        chunks: list[_ScoringChunk] = []
        ordered_requests = list(enumerate(prepared_requests))
        ordered_requests.sort(key=self._loglikelihood_request_sort_key)
        for request_index, (prefix_ids, target_ids, metadata) in ordered_requests:
            chunks.extend(
                self._build_loglikelihood_chunks(
                    request_index=request_index,
                    prefix_ids=prefix_ids,
                    target_ids=target_ids,
                    metadata=metadata,
                )
            )

        chunk_scores = self._score_chunks(chunks, batch_size=batch_size)
        totals = [
            LoglikelihoodOutput(
                logprob=0.0,
                is_greedy=True,
                token_count=0,
                metadata={
                    key: value
                    for key, value in metadata.items()
                    if key != _LOGLIKELIHOOD_DISABLE_CHUNK_PROGRESS_METADATA_KEY
                },
            )
            for _prefix_ids, _target_ids, metadata in prepared_requests
        ]
        for chunk, chunk_output in zip(chunks, chunk_scores, strict=True):
            current = totals[chunk.request_index]
            totals[chunk.request_index] = LoglikelihoodOutput(
                logprob=current.logprob + chunk_output.logprob,
                is_greedy=current.is_greedy and chunk_output.is_greedy,
                token_count=current.token_count + chunk_output.token_count,
                metadata=current.metadata,
            )
        return totals

    # Flush one submitted scoring batch and publish request-level outputs back to the caller.
    def _emit_scored_loglikelihood_batch(
        self,
        prepared_batch: list[tuple[Any, tuple[list[int], list[int], dict[str, Any]]]],
        put_result: Any,
    ) -> None:
        """Implement emit scored loglikelihood batch for base transformer session."""
        batch_outputs = self._score_prepared_loglikelihood_requests(
            [prepared_request for _request_key, prepared_request in prepared_batch],
            batch_size=len(prepared_batch),
        )
        for (request_key, _prepared_request), output in zip(prepared_batch, batch_outputs, strict=True):
            put_result(request_key, output)

    # Pick the token used as synthetic left context when a scored request has no explicit prefix.
    def _prefix_token_id(self) -> int:
        """Implement prefix token id for base transformer session."""
        for token_id in (
            getattr(self.tokenizer, "bos_token_id", None),
            getattr(self.tokenizer, "eos_token_id", None),
            getattr(self.tokenizer, "pad_token_id", None),
        ):
            if token_id is not None:
                return int(token_id)
        raise ValueError(
            "token-level scoring requires tokenizer.bos_token_id, eos_token_id, or pad_token_id"
        )

    # Decode the synthetic prefix token once so callers can detect explicit BOS-prefixed text.
    def _decoded_prefix_token_text(self) -> str | None:
        """Implement decoded prefix token text for base transformer session."""
        with suppress(Exception):
            decoded = self.tokenizer.decode(
                [self._prefix_token_id()],
                skip_special_tokens=False,
            )
            if decoded:
                return str(decoded)
        with suppress(Exception):
            decoded = self.tokenizer.decode(
                self._prefix_token_id(),
                skip_special_tokens=False,
            )
            if decoded:
                return str(decoded)
        return None

    # Resolve the finite scoring window the model/tokenizer expose, with a conservative fallback.
    def _max_scoring_input_length(self) -> int:
        """Implement max scoring input length for base transformer session."""
        model_length = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        tokenizer_length = getattr(self.tokenizer, "model_max_length", None)
        candidate_lengths = [
            int(length)
            for length in (model_length, tokenizer_length)
            if isinstance(length, int) and 1 < length < 1_000_000
        ]
        if candidate_lengths:
            return min(candidate_lengths)
        return 2048


    # Standard and compat engines do not need to alter attention kernels during token scoring.
    @contextmanager
    def _scoring_attention_context(self) -> Any:
        """Implement scoring attention context for base transformer session."""
        yield

    # Standard and compat engines also leave generation attention unchanged unless a subclass opts in.
    @contextmanager
    def _generation_attention_context(self) -> Any:
        yield

    # Log the generation backend once per suite so repeated batches do not spam the output.
    def _log_generation_execution(self) -> None:
        """Implement log generation execution for base transformer session."""
        with self._state_lock:
            if self.execution_logged:
                return
            backend = self.generation_backend
            attention = self.effective_attn_implementation or self.requested_attn_implementation
            batch_size_cap = self.standard_batch_size_cap
            self.execution_logged = True
        get_logger().info(
            "transformer generation using backend=%s attention=%s batch_size_cap=%s",
            backend,
            attention,
            batch_size_cap,
        )

    # Choose the lock that matches the tokenizer instance currently doing the work.
    def _lock_for_tokenizer(self, tokenizer: Any) -> threading.RLock:
        """Implement lock for tokenizer for base transformer session."""
        if tokenizer is not None and tokenizer is self.prepare_tokenizer and tokenizer is not self.tokenizer:
            return self._prepare_tokenizer_lock
        return self._tokenizer_lock

    # Render and tokenize one generation request for APIs that consume explicit prompt ids.
    def _prepare_request_for_generation(self, request: GenerationRequest) -> tuple[str, list[int]]:
        """Prepare request for generation."""
        with self._tokenizer_lock:
            rendered_prompt = self._render_request(request)
            input_ids = (
                list(request.input_ids)
                if request.input_ids is not None
                else self.tokenizer(
                    rendered_prompt,
                    add_special_tokens=False,
                )["input_ids"]
            )
        return rendered_prompt, input_ids


# Load model/tokenizer state once so modern and compat sessions share the same initialization path.
def load_transformer_runtime(
    config: _TransformersCommonConfig,
    model_config: Model,
) -> _LoadedTransformerRuntime:
    """Load transformer runtime. Preserve the fallback order expected by the surrounding caller."""
    import torch
    from transformers import AutoModelForCausalLM
    _patch_transformers_no_tie_weights_context_once()

    _seed_transformer_runtime(config.seed)

    trust_remote_code = (
        config.trust_remote_code
        if config.trust_remote_code is not None
        else model_config.trust_remote_code
    )
    tokenizer_source = _resolve_tokenizer_source(model_config)
    tokenizer = _load_tokenizer_from_model(
        tokenizer_source,
        revision=model_config.revision,
        trust_remote_code=trust_remote_code,
        **model_config.tokenizer_kwargs,
    )
    tokenizer.padding_side = config.padding_side

    load_kwargs = {
        **model_config.model_kwargs,
        "revision": model_config.revision,
        "trust_remote_code": trust_remote_code,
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
    if config.device_map is not None:
        load_kwargs["device_map"] = config.device_map

    model = _load_model_with_compat_fallback(
        AutoModelForCausalLM,
        model_config.path,
        load_kwargs,
    )
    _seed_with_internal_apis(model, config.seed)
    freeze = getattr(model, "requires_grad_", None)
    if callable(freeze):
        freeze(False)
    model.eval()

    if config.device_map is None:
        device = config.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        try:
            model.to(device)
        except NotImplementedError as exc:
            if "Cannot copy out of meta tensor; no data!" not in str(exc):
                raise

            get_logger().warning(
                "transformers returned a meta-initialized model for %s; reloading with device_map=%s",
                model_config.path,
                device,
            )
            model = _load_model_with_compat_fallback(
                AutoModelForCausalLM,
                model_config.path,
                {
                    **load_kwargs,
                    "device_map": device,
                },
            )
            freeze = getattr(model, "requires_grad_", None)
            if callable(freeze):
                freeze(False)
            model.eval()
        input_device = torch.device(device)
    else:
        input_device = _resolve_input_device(model, prefer=config.device)

    _normalize_tokenizer_special_tokens(tokenizer=tokenizer, model=model)

    # Persist the attention mode the loader really managed to initialize so the session does not
    # pretend paged FA2 is active after a compatibility retry switched backends.
    requested_attn_implementation = getattr(model, "_evalution_loader_attn_implementation", None)
    if requested_attn_implementation is None:
        requested_attn_implementation = (
            getattr(model.config, "_attn_implementation", None)
            or getattr(model.config, "attn_implementation", None)
            or raw_attn_implementation
        )
    # Preserve paged execution when the requested backend degrades from FA2 to SDPA.
    if (
        raw_attn_implementation == "paged|flash_attention_2"
        and requested_attn_implementation == "sdpa"
    ):
        requested_attn_implementation = "paged|sdpa"

    return _LoadedTransformerRuntime(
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
    )


def _patch_transformers_no_tie_weights_context_once() -> None:
    """Make transformers.no_tie_weights execution-scoped instead of process-global.

    Upstream transformers currently swaps `PreTrainedModel.tie_weights` at the class level inside
    `initialization.no_tie_weights()`. Concurrent model loads can therefore suppress `tie_weights()`
    on the wrong model/thread. Evalution loads models concurrently in compare tests, so mirror the
    upstream context-scoped stop-gap locally until the equivalent transformers fix is available.
    """
    try:
        import transformers.initialization as initialization
        import transformers.modeling_utils as modeling_utils
    except Exception:
        return

    PreTrainedModel = getattr(modeling_utils, "PreTrainedModel", None)
    current_no_tie_weights = getattr(initialization, "no_tie_weights", None)
    current_tie_weights = getattr(PreTrainedModel, "tie_weights", None)
    if PreTrainedModel is None or not callable(current_no_tie_weights) or not callable(current_tie_weights):
        return

    with _TRANSFORMERS_NO_TIE_WEIGHTS_PATCH_LOCK:
        current_no_tie_weights = getattr(initialization, "no_tie_weights", None)
        current_tie_weights = getattr(PreTrainedModel, "tie_weights", None)
        if not callable(current_no_tie_weights) or not callable(current_tie_weights):
            return
        if getattr(current_no_tie_weights, "__evalution_context_patch__", False):
            return

        original_tie_weights = current_tie_weights

        def _context_scoped_tie_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
            """Implement context scoped tie weights for this module."""
            if _TRANSFORMERS_NO_TIE_WEIGHTS_ACTIVE.get():
                return None
            return original_tie_weights(self, *args, **kwargs)

        _context_scoped_tie_weights.__evalution_context_patch__ = True
        _context_scoped_tie_weights.__wrapped__ = original_tie_weights
        PreTrainedModel.tie_weights = _context_scoped_tie_weights

        @contextmanager
        def _context_scoped_no_tie_weights():
            """Implement context scoped no tie weights for this module."""
            token = _TRANSFORMERS_NO_TIE_WEIGHTS_ACTIVE.set(True)
            try:
                yield
            finally:
                _TRANSFORMERS_NO_TIE_WEIGHTS_ACTIVE.reset(token)

        _context_scoped_no_tie_weights.__evalution_context_patch__ = True
        _context_scoped_no_tie_weights.__wrapped__ = current_no_tie_weights
        initialization.no_tie_weights = _context_scoped_no_tie_weights


def _resolve_tokenizer_source(model_config: Model) -> Any:
    """Resolve tokenizer source."""
    if model_config.tokenizer is not None:
        return model_config.tokenizer
    if model_config.tokenizer_path is not None:
        return model_config.tokenizer_path
    return model_config.path


def _is_dense_weight_file(path_or_name: str) -> bool:
    # Detect dense checkpoint payloads so GGUF-only repos do not get mixed with standard HF weights.
    """Implement is dense weight file for this module."""
    filename = Path(path_or_name).name
    return filename.endswith(".safetensors") or filename in {
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "model.safetensors.index.json",
        "flax_model.msgpack",
        "tf_model.h5",
    }


def _single_gguf_file_from_entries(entries: list[str]) -> str | None:
    # Infer the one GGUF payload only when no dense checkpoint files are present alongside it.
    """Implement single gguf file from entries for this module."""
    if any(_is_dense_weight_file(entry) for entry in entries):
        return None
    gguf_files = [entry for entry in entries if entry.lower().endswith(".gguf")]
    if len(gguf_files) != 1:
        return None
    return gguf_files[0]


def _list_local_source_entries(path: Path) -> list[str]:
    # Walk local model directories once so direct GGUF files and unpacked repo snapshots normalize
    # to the same Hugging Face `gguf_file` contract.
    """Implement list local source entries for this module."""
    if path.is_file():
        return [path.name]
    if not path.is_dir():
        return []
    return [str(child.relative_to(path)).replace(os.sep, "/") for child in path.rglob("*") if child.is_file()]


def _list_hub_repo_entries(repo_id: str, *, revision: str | None) -> list[str]:
    # Query Hub file names lazily only for retry fallback paths so normal repo loads avoid extra
    # network round-trips.
    """Implement list hub repo entries for this module."""
    from huggingface_hub import HfApi

    return list(HfApi().list_repo_files(repo_id=repo_id, revision=revision, repo_type="model"))


def _normalize_single_gguf_tokenizer_source(
    pretrained_model_name_or_path_or_tokenizer: Any,
    *,
    revision: str | None = None,
    kwargs: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    # Convert direct `.gguf` files or single-GGUF-only repos into the `(source, gguf_file)` shape
    # expected by HF and Tokenicer.
    """Normalize single gguf tokenizer source. Keep the scoring path explicit so benchmark-specific behavior stays auditable."""
    normalized_kwargs = dict(kwargs or {})
    if normalized_kwargs.get("gguf_file"):
        return pretrained_model_name_or_path_or_tokenizer, normalized_kwargs

    if not isinstance(pretrained_model_name_or_path_or_tokenizer, (str, os.PathLike)):
        return pretrained_model_name_or_path_or_tokenizer, normalized_kwargs

    source = os.fspath(pretrained_model_name_or_path_or_tokenizer)
    local_path = Path(source).expanduser()
    if local_path.exists():
        local_entries = _list_local_source_entries(local_path)
        gguf_file = _single_gguf_file_from_entries(local_entries)
        if gguf_file is None:
            return pretrained_model_name_or_path_or_tokenizer, normalized_kwargs
        if local_path.is_file():
            return str(local_path.parent), {**normalized_kwargs, "gguf_file": gguf_file}
        return str(local_path), {**normalized_kwargs, "gguf_file": gguf_file}

    with suppress(Exception):
        repo_entries = _list_hub_repo_entries(source, revision=revision)
        gguf_file = _single_gguf_file_from_entries(repo_entries)
        if gguf_file is not None:
            return source, {**normalized_kwargs, "gguf_file": gguf_file}

    return pretrained_model_name_or_path_or_tokenizer, normalized_kwargs


def _load_tokenizer(source: Any, **kwargs: Any) -> Any:
    """Use GPT-QModel checkpoint normalization when its tokenizer is installed."""
    try:
        from gptqmodel_torch.tokenization import Tokenicer
    except ModuleNotFoundError as exc:
        if exc.name not in {"gptqmodel_torch", "gptqmodel_torch.tokenization"}:
            raise
    else:
        if isinstance(source, os.PathLike):
            source = os.fspath(source)
        return Tokenicer.load(source, strict=False, **kwargs)

    if not isinstance(source, (str, os.PathLike)):
        return source
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source, **kwargs)


def _load_tokenizer_from_model(
    pretrained_model_name_or_path_or_tokenizer: Any,
    **kwargs: Any,
) -> Any:
    """Load tokenizer from model."""
    try:
        return _load_tokenizer(pretrained_model_name_or_path_or_tokenizer, **kwargs)
    except Exception:
        normalized_source, normalized_kwargs = _normalize_single_gguf_tokenizer_source(
            pretrained_model_name_or_path_or_tokenizer,
            revision=kwargs.get("revision"),
            kwargs=kwargs,
        )
        if (
            normalized_source == pretrained_model_name_or_path_or_tokenizer
            and normalized_kwargs == kwargs
        ):
            raise
        return _load_tokenizer(normalized_source, **normalized_kwargs)


def _normalize_tokenizer_special_tokens(tokenizer: Any, *, model: Any | None = None) -> None:
    """Normalize tokenizer special tokens. Keep the scoring path explicit so benchmark-specific behavior stays auditable."""
    if tokenizer is None:
        return

    auto_fix_pad_token = getattr(tokenizer, "auto_fix_pad_token", None)
    if not callable(auto_fix_pad_token):
        if getattr(tokenizer, "pad_token_id", None) is None:
            config = getattr(model, "config", None)
            text_config = getattr(config, "text_config", None) or config
            pad_id = getattr(text_config, "pad_token_id", None)
            if pad_id is not None:
                tokenizer.pad_token_id = pad_id
            elif getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
        return

    if model is None:
        try:
            auto_fix_pad_token(strict=False)
        except Exception:
            return
        return

    with suppress(Exception):
        auto_fix_pad_token(model, strict=False)


def _seed_transformer_runtime(seed: int | None) -> None:
    """Implement seed transformer runtime for this module."""
    if seed is None:
        return

    # Import the module object first so tests can monkeypatch `transformers.set_seed` directly and
    # so lazy-exported builds still route through one stable attribute lookup.
    with suppress(Exception):
        transformers = sys.modules.get("transformers")
        if transformers is None:
            import transformers as transformers_module

            transformers = transformers_module

        transformers_set_seed = getattr(transformers, "set_seed", None)
        if callable(transformers_set_seed):
            transformers_set_seed(seed)

    # Keep Evalution's own RNG synchronization explicit even when transformers exposes set_seed(),
    # because downstream releases are free to narrow or expand what that helper touches.
    random.seed(seed)

    with suppress(Exception):
        import numpy as np

        np.random.seed(seed)

    with suppress(Exception):
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)


def _seed_with_internal_apis(obj: Any, seed: int | None) -> None:
    """Implement seed with internal apis for this module."""
    if seed is None:
        return
    for method_name in ("set_seed", "manual_seed", "seed", "reset_rng"):
        method = getattr(obj, method_name, None)
        if callable(method):
            with suppress(Exception):
                method(seed)
                return


# Guard modern paged-attention engines with the package version that first shipped continuous batching.
def transformers_continuous_batching_support() -> tuple[bool, str]:
    """Implement transformers continuous batching support for this module."""
    import transformers

    installed_version = Version(transformers.__version__)
    if installed_version < _CONTINUOUS_BATCHING_MIN_TRANSFORMERS_VERSION:
        return (
            False,
            (
                f"transformers {installed_version} is older than "
                f"{_CONTINUOUS_BATCHING_MIN_TRANSFORMERS_VERSION}, which is the first release "
                "that ships generation/continuous_batching"
            ),
        )

    with suppress(Exception):
        from transformers import ContinuousBatchingManager  # noqa: F401

        return True, f"transformers {installed_version} provides ContinuousBatchingManager"

    return False, f"transformers {installed_version} does not expose ContinuousBatchingManager"


# Retry without newer load kwargs when older transformers releases reject them at model load time.
def _load_model_with_compat_fallback(
    loader: Any,
    model_path: str,
    load_kwargs: dict[str, Any],
) -> Any:
    """Load model with compat fallback."""
    attempt_kwargs = dict(load_kwargs)
    while True:
        try:
            model = loader.from_pretrained(model_path, **attempt_kwargs)
            with suppress(Exception):
                setattr(
                    model,
                    "_evalution_loader_attn_implementation",
                    attempt_kwargs.get("attn_implementation"),
                )
            return model
        except TypeError as exc:
            fallback_kwargs, retry_action = _loader_kwargs_compat_fallback(attempt_kwargs, exc)
            if fallback_kwargs is None or retry_action is None:
                raise
            get_logger().warning(
                "transformers model loader rejected %s; retrying %s",
                sorted(_unexpected_loader_kwargs(exc)),
                retry_action,
            )
            attempt_kwargs = fallback_kwargs
        except (ImportError, OSError) as exc:
            fallback_kwargs, retry_action = _loader_import_compat_fallback(attempt_kwargs, exc)
            if fallback_kwargs is None or retry_action is None:
                raise
            get_logger().warning(
                "transformers model loader failed importing optional attention backend: %s; retrying %s",
                exc,
                retry_action,
            )
            attempt_kwargs = fallback_kwargs


# Detect specific loader kwargs that older transformers builds report as unexpected.
def _unexpected_loader_kwargs(exc: TypeError) -> set[str]:
    """Implement unexpected loader kwargs for this module."""
    return set(_UNEXPECTED_LOADER_KWARG_PATTERN.findall(str(exc)))


def _loader_kwargs_compat_fallback(
    load_kwargs: dict[str, Any],
    exc: TypeError,
) -> tuple[dict[str, Any] | None, str | None]:
    """Implement loader kwargs compat fallback for this module. Preserve the fallback order expected by the surrounding caller."""
    unexpected_kwargs = _unexpected_loader_kwargs(exc)
    if not unexpected_kwargs:
        return None, None

    fallback_kwargs = dict(load_kwargs)
    actions: list[str] = []

    if "dtype" in unexpected_kwargs and "dtype" in fallback_kwargs:
        dtype_value = fallback_kwargs.pop("dtype")
        fallback_kwargs.setdefault("torch_dtype", dtype_value)
        actions.append("with torch_dtype compatibility alias")

    for key in ("attn_implementation", "torch_dtype"):
        if key in unexpected_kwargs and key in fallback_kwargs:
            fallback_kwargs.pop(key)
            actions.append(f"without {key}")

    if fallback_kwargs == load_kwargs or not actions:
        return None, None

    return fallback_kwargs, ", then ".join(actions)


def _loader_import_compat_fallback(
    load_kwargs: dict[str, Any],
    exc: ImportError | OSError,
) -> tuple[dict[str, Any] | None, str | None]:
    """Do not mask optional attention-backend import failures with a silent fallback."""

    del load_kwargs, exc
    return None, None


def _resolve_input_device(model: Any, *, prefer: str | None = None) -> Any:
    """Resolve input device. Preserve the fallback order expected by the surrounding caller."""
    import torch

    if prefer is not None:
        return torch.device(prefer)

    hf_device_map = getattr(model, "hf_device_map", {})
    saw_cpu_only = False
    for device in hf_device_map.values():
        if isinstance(device, int):
            return torch.device(f"cuda:{device}")

        normalized = str(device).strip()
        if normalized in {"", "disk"}:
            continue
        if normalized == "cpu":
            saw_cpu_only = True
            continue
        return torch.device(normalized)

    if saw_cpu_only:
        return torch.device("cpu")

    model_device = getattr(model, "device", None)
    if model_device is not None:
        return torch.device(str(model_device))

    for attr_name in ("parameters", "buffers"):
        iterator = getattr(model, attr_name, None)
        if not callable(iterator):
            continue
        try:
            tensor = next(iterator())
        except (StopIteration, TypeError):
            continue
        except Exception:
            continue
        return tensor.device

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _clone_prepare_tokenizer(
    *,
    tokenizer: Any,
    model_config: Model,
    trust_remote_code: bool | None,
    model: Any | None = None,
) -> Any | None:
    """Implement clone prepare tokenizer for this module."""
    with suppress(Exception):
        resolved_trust_remote_code = (
            trust_remote_code if trust_remote_code is not None else False
        )
        tokenizer_source = _resolve_tokenizer_source(model_config)
        prepare_tokenizer = _load_tokenizer_from_model(
            tokenizer_source,
            revision=model_config.revision,
            trust_remote_code=resolved_trust_remote_code,
            **model_config.tokenizer_kwargs,
        )
        prepare_tokenizer.padding_side = tokenizer.padding_side
        _normalize_tokenizer_special_tokens(tokenizer=prepare_tokenizer, model=model)
        return prepare_tokenizer
    return None


# Build stop-string criteria only when the installed transformers release exposes that API.
def _build_stop_criteria(tokenizer: Any, stop_strings: list[str]) -> Any | None:
    """Build stop criteria."""
    with suppress(Exception):
        from transformers import StopStringCriteria

        return StopStringCriteria(tokenizer, stop_strings)
    return None


def _common_stop_strings(batch: list[GenerationRequest]) -> list[str] | None:
    """Implement common stop strings for this module."""
    if not batch:
        return None

    first = batch[0].stop
    if all(request.stop == first for request in batch):
        return first
    return None


def _truncate_at_stop(text: str, stop_strings: list[str]) -> str:
    """Implement truncate at stop for this module."""
    if not stop_strings:
        return text

    cut_points = [text.find(stop) for stop in stop_strings if stop and stop in text]
    if not cut_points:
        return text
    return text[: min(cut_points)]


def _base_attn_implementation(attn_implementation: str | None) -> str | None:
    """Implement base attn implementation for this module."""
    if attn_implementation is None:
        return None
    if attn_implementation.startswith("paged|"):
        return attn_implementation.split("paged|", maxsplit=1)[1]
    return attn_implementation


def _requests_paged_attention(attn_implementation: str | None) -> bool:
    """Implement requests paged attention for this module."""
    return isinstance(attn_implementation, str) and attn_implementation.startswith("paged|")


def _fallback_batch_size(batch_size: int) -> int:
    """Implement fallback batch size for this module."""
    if batch_size <= 1:
        return 1
    return _friendly_batch_size(max(1, batch_size // 2))


def _is_out_of_memory_error(exc: BaseException) -> bool:
    """Detect accelerator OOM errors across torch versions and device types."""
    import torch

    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return "out of memory" in message and any(
        marker in message for marker in ("cuda", "hip", "mps", "npu", "xpu")
    )


def _release_accelerator_memory() -> None:
    """Drop cached allocator blocks before retrying a smaller batch."""
    gc.collect()
    with suppress(Exception):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _normalize_batch_size(batch_size: int | str) -> int | str:
    """Normalize batch size. Keep the scoring path explicit so benchmark-specific behavior stays auditable."""
    if batch_size == _AUTO_BATCH_SIZE:
        return _AUTO_BATCH_SIZE
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer or 'auto'")
    return batch_size


def _friendly_batch_size(raw_batch_size: int) -> int:
    """Implement friendly batch size for this module."""
    friendly = 1
    for candidate in _AUTO_BATCH_LADDER:
        if candidate > raw_batch_size:
            break
        friendly = candidate
    return max(1, friendly)
