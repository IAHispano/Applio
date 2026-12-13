"""Check feature retrieval when a search has fewer neighbors than requested."""

from types import SimpleNamespace

import faiss
import numpy as np
import torch

from backend.infer.pipeline import Pipeline


def _retrieve(index, queries, rate=1.0):
    config = SimpleNamespace(device="cpu", x_pad=1, x_query=1, x_center=2, x_max=3)
    pipe = Pipeline(32000, config, is_hsvc=True)
    bank = index.reconstruct_n(0, index.ntotal)
    with np.errstate(divide="raise", invalid="raise"):
        return pipe._retrieve_speaker_embeddings(queries, index, bank, rate)


def test_empty_index_keeps_content():
    queries = torch.tensor([[[1.0, 0.0], [3.0, 4.0]]])
    torch.testing.assert_close(_retrieve(faiss.IndexFlatL2(2), queries), queries)


def test_unoccupied_search_cell_only_skips_its_own_frame():
    # A query in the second cell finds no neighbors even though the index
    # contains vectors. FAISS pads the result for that frame with -1 IDs.
    centers = faiss.IndexFlatL2(2)
    centers.add(np.array([[0, 0], [10, 10], [20, 20]], dtype=np.float32))
    index = faiss.IndexIVFFlat(centers, 2, 3)
    index.add(np.array([[0, 0], [3, 0], [20, 20]], dtype=np.float32))
    queries = torch.tensor([[[1.0, 0.0], [9.0, 10.0]]])
    # Squared distances of 1 and 4 yield normalized weights 16/17 and 1/17.
    expected = torch.tensor([[[3 / 17, 0.0], [9.0, 10.0]]])
    torch.testing.assert_close(_retrieve(index, queries), expected)
    torch.testing.assert_close(
        _retrieve(index, queries, 0.75), queries.lerp(expected, 0.75)
    )


def test_valid_results_keep_the_original_weighting():
    rng = np.random.default_rng(42)
    bank = rng.standard_normal((16, 8), dtype=np.float32)
    index = faiss.IndexFlatL2(8)
    index.add(bank)
    samples = np.vstack([bank[0], rng.standard_normal((4, 8), dtype=np.float32)])
    scores, ids = index.search(samples, 8)
    weights = np.square(1 / np.maximum(scores, 1e-6))
    weights /= weights.sum(axis=1, keepdims=True)
    expected = np.sum(bank[ids] * weights[:, :, None], axis=1)
    actual = _retrieve(index, torch.from_numpy(samples)[None])
    np.testing.assert_array_equal(actual[0].numpy(), expected)
