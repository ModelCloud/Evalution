# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# GPU=-1
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from evalution.engines import transformers_common as common


def test_uses_gptqmodel_tokenizer_if_available(monkeypatch, tmp_path):
    calls = []

    def load(source, **kwargs):
        calls.append((source, kwargs))
        return object()

    owned = SimpleNamespace(Tokenicer=SimpleNamespace(load=load))
    monkeypatch.setitem(sys.modules, "gptqmodel_torch.tokenization", owned)
    common._load_tokenizer_from_model(tmp_path, trust_remote_code=False, revision="test")
    assert calls == [(str(tmp_path), {"strict": False, "trust_remote_code": False, "revision": "test"})]


def test_transformers_alone_loads_local_assets_and_normalizes_padding(monkeypatch, tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    monkeypatch.setitem(sys.modules, "gptqmodel_torch.tokenization", None)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "[EOS]": 2}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(tmp_path)
    loaded = common._load_tokenizer_from_model(tmp_path, local_files_only=True)
    assert loaded.encode("hello") == [1]
    assert common._load_tokenizer_from_model(loaded) is loaded
    common._normalize_tokenizer_special_tokens(loaded)
    assert loaded.pad_token_id == loaded.eos_token_id == 2
    loaded.pad_token = None
    common._normalize_tokenizer_special_tokens(loaded, model=SimpleNamespace(config=SimpleNamespace(pad_token_id=0)))
    assert loaded.pad_token_id == 0


@pytest.mark.parametrize("kind", ["file", "directory", "hub", "mixed"])
def test_gguf_retry_preserves_revision_and_original_error(monkeypatch, tmp_path, kind):
    filename = "model.gguf"
    repo = "publisher/checkpoint"
    entries = [filename, "model.safetensors"] if kind == "mixed" else [filename]
    (tmp_path / filename).write_bytes(b"GGUF")
    source = {"file": str(tmp_path / filename), "directory": str(tmp_path)}.get(kind, repo)
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        if "gguf_file" not in kwargs:
            raise ValueError("missing gguf_file")
        return "loaded"

    monkeypatch.setattr(common, "_load_tokenizer", load)
    monkeypatch.setattr(common, "_list_hub_repo_entries", lambda repo_id, *, revision: entries)
    options = {"revision": "pinned", "trust_remote_code": False}
    if kind == "mixed":
        with pytest.raises(ValueError, match="missing gguf_file"):
            common._load_tokenizer_from_model(source, **options)
        assert calls == [(source, options)]
    else:
        assert common._load_tokenizer_from_model(source, **options) == "loaded"
        target = repo if kind == "hub" else str(tmp_path)
        assert calls == [(source, options), (target, {**options, "gguf_file": filename})]


def test_normalize_tokenizer_special_tokens_calls_auto_fix_with_model_when_present() -> None:
    """Verify normalize tokenizer special tokens calls auto fix with model when present. Keep the scoring path explicit so benchmark-specific behavior stays auditable."""
    calls: list[tuple[object | None, bool, object]] = []
    model = SimpleNamespace()

    class FakeTokenizer:
        """Provide the fake tokenizer helper used by the surrounding tests."""
        def auto_fix_pad_token(self, model=None, strict: bool = True, pad_tokens: object = None) -> None:
            """Implement auto fix pad token for fake tokenizer."""
            calls.append((model, strict, pad_tokens))

    common._normalize_tokenizer_special_tokens(tokenizer=FakeTokenizer(), model=model)

    assert calls == [(model, False, None)]


def test_normalize_tokenizer_special_tokens_calls_auto_fix_without_model_when_absent() -> None:
    """Verify normalize tokenizer special tokens calls auto fix without model when absent. Keep the scoring path explicit so benchmark-specific behavior stays auditable."""
    calls: list[tuple[object | None, bool]] = []

    class FakeTokenizer:
        """Provide the fake tokenizer helper used by the surrounding tests."""
        def auto_fix_pad_token(self, strict: bool = True) -> None:
            """Implement auto fix pad token for fake tokenizer."""
            calls.append((None, strict))

    common._normalize_tokenizer_special_tokens(tokenizer=FakeTokenizer(), model=None)

    assert calls == [(None, False)]
