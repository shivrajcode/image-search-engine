import numpy as np
import pytest

from image_search.index import VectorIndex


def unit(*values):
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


@pytest.fixture
def index():
    idx = VectorIndex(dim=3)
    idx.add(np.array([10, 20, 30]), np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(1, 1, 0)]))
    return idx


def test_search_returns_best_matches_first(index):
    hits = index.search(unit(1, 0.1, 0), k=3)
    assert [i for i, _ in hits] == [10, 30, 20]
    assert hits[0][1] == pytest.approx(float(unit(1, 0.1, 0) @ unit(1, 0, 0)), abs=1e-6)


def test_search_limits_to_k_and_to_index_size(index):
    assert len(index.search(unit(1, 0, 0), k=1)) == 1
    assert len(index.search(unit(1, 0, 0), k=50)) == 3


def test_search_can_exclude_ids(index):
    hits = index.search(unit(1, 0, 0), k=2, exclude={10})
    assert [i for i, _ in hits] == [30, 20]


def test_remove(index):
    assert index.remove(np.array([10])) == 1
    assert len(index) == 2
    assert 10 not in [i for i, _ in index.search(unit(1, 0, 0), k=3)]


def test_empty_index_returns_nothing():
    assert VectorIndex(dim=3).search(unit(1, 0, 0), k=5) == []


def test_rejects_wrong_dimension(index):
    with pytest.raises(ValueError):
        index.add(np.array([1]), np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        index.search(np.zeros(4, dtype=np.float32), k=1)


def test_rejects_mismatched_ids_and_vectors(index):
    with pytest.raises(ValueError):
        index.add(np.array([1, 2]), np.zeros((1, 3), dtype=np.float32))


def test_rejects_duplicate_ids(index):
    with pytest.raises(ValueError):
        index.add(np.array([10]), unit(0, 0, 1))
    with pytest.raises(ValueError):
        VectorIndex(dim=3).add(np.array([1, 1]), np.stack([unit(1, 0, 0), unit(0, 1, 0)]))


def test_matches_brute_force_after_growth_and_removals():
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((3000, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = np.arange(1, 3001)
    index = VectorIndex(dim=16)
    for start in range(0, 3000, 700):  # several adds, past the initial capacity
        index.add(ids[start : start + 700], vectors[start : start + 700])

    removed = ids[::3]
    assert index.remove(np.concatenate([removed, [99_999]])) == len(removed)
    keep = np.ones(3000, dtype=bool)
    keep[::3] = False
    assert len(index) == keep.sum()

    query = vectors[1]
    expected_scores = vectors[keep] @ query
    expected_ids = ids[keep][np.argsort(-expected_scores)][:10]
    assert [i for i, _ in index.search(query, k=10)] == expected_ids.tolist()

    index.add(removed[:5], vectors[::3][:5])  # removed ids can be re-added
    assert len(index) == keep.sum() + 5
