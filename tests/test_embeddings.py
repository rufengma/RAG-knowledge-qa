"""Tests for batched embedding (src/embeddings.py).

Pure offline unit tests: the embedding clients themselves are stubbed, so
no model download, no API key, no network.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.embeddings import EmbeddingClient, embed_in_batches


class StubClient(EmbeddingClient):
    """Deterministic fake embedder: vector = [len(text), index] per text.

    Records every batch it receives so tests can assert on batching.
    """

    def __init__(self, dim: int = 2):
        self._dim = dim
        self.batches: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.batches.append(list(texts))
        rows = [[float(len(t)), float(i)] for i, t in enumerate(texts)]
        return np.array(rows, dtype=np.float32)

    @property
    def dim(self) -> int:
        return self._dim


class TestEmbedInBatches:
    def test_single_batch_when_fewer_texts_than_batch_size(self):
        client = StubClient()
        out = embed_in_batches(client, ["a", "bb", "ccc"], batch_size=32)
        assert len(client.batches) == 1
        assert client.batches[0] == ["a", "bb", "ccc"]
        assert out.shape == (3, 2)
        assert out.dtype == np.float32

    def test_splits_into_batches_and_preserves_order(self):
        client = StubClient()
        texts = [f"t{i}" for i in range(7)]
        out = embed_in_batches(client, texts, batch_size=3)
        assert client.batches == [["t0", "t1", "t2"], ["t3", "t4", "t5"], ["t6"]]
        # Concatenated rows must line up with the input order: row i is
        # [len(text_i), index-within-its-batch], so check batch boundaries.
        assert out.shape == (7, 2)
        assert out[0, 0] == 2.0 and out[6, 0] == 2.0
        assert out[3, 1] == 0.0  # first row of the second batch
        assert out[6, 1] == 0.0  # first (only) row of the third batch

    def test_batch_size_one_calls_embed_per_text(self):
        client = StubClient()
        out = embed_in_batches(client, ["x", "yy"], batch_size=1)
        assert client.batches == [["x"], ["yy"]]
        assert out.shape == (2, 2)

    def test_exact_multiple_has_no_empty_trailing_batch(self):
        client = StubClient()
        embed_in_batches(client, ["a", "b", "c", "d"], batch_size=2)
        assert client.batches == [["a", "b"], ["c", "d"]]

    def test_empty_input_delegates_to_client_once(self):
        client = StubClient()
        out = embed_in_batches(client, [], batch_size=4)
        assert client.batches == [[]]
        assert out.shape[0] == 0  # no rows; shape is whatever the client returns

    def test_invalid_batch_size_raises(self):
        client = StubClient()
        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            embed_in_batches(client, ["a"], batch_size=0)
        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            embed_in_batches(client, ["a"], batch_size=-5)
        assert client.batches == []  # nothing embedded before the error
