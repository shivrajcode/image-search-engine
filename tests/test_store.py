import numpy as np
import pytest

from image_search.store import DuplicateImageError, MetadataStore, NewImageRecord


def new_record(sha: str, **overrides) -> NewImageRecord:
    values = {
        "sha256": sha,
        "filename": f"{sha}.png",
        "original_name": "shoe.png",
        "title": "Red shoe",
        "source_url": "https://shop.example.com/shoe",
        "tags": ["shoes", "red"],
        "width": 10,
        "height": 20,
    }
    values.update(overrides)
    return NewImageRecord(**values)


@pytest.fixture
def store(tmp_path):
    instance = MetadataStore(tmp_path / "db.sqlite3")
    yield instance
    instance.close()


def test_insert_and_get_round_trip(store):
    vector = np.arange(4, dtype=np.float32)
    created = store.insert(new_record("a"), vector)
    assert store.get(created.id) == created
    assert store.get_by_sha256("a") == created
    assert created.tags == ["shoes", "red"]
    np.testing.assert_array_equal(store.get_embedding(created.id), vector)


def test_duplicate_hash_is_rejected(store):
    store.insert(new_record("a"), np.zeros(4, dtype=np.float32))
    with pytest.raises(DuplicateImageError):
        store.insert(new_record("a"), np.zeros(4, dtype=np.float32))


def test_list_is_newest_first_and_paginated(store):
    ids = [store.insert(new_record(s), np.zeros(4, dtype=np.float32)).id for s in "abc"]
    assert [r.id for r in store.list(0, 2)] == [ids[2], ids[1]]
    assert [r.id for r in store.list(2, 2)] == [ids[0]]
    assert store.count() == 3


def test_get_many_ignores_unknown_ids(store):
    first = store.insert(new_record("a"), np.zeros(4, dtype=np.float32))
    assert set(store.get_many([first.id, 999])) == {first.id}
    assert store.get_many([]) == {}


def test_delete_returns_the_removed_record(store):
    created = store.insert(new_record("a"), np.zeros(4, dtype=np.float32))
    assert store.delete(created.id) == created
    assert store.delete(created.id) is None
    assert store.get(created.id) is None


def test_iterators_cover_every_row_in_batches(store):
    for i in range(5):
        store.insert(new_record(f"s{i}"), np.full(4, i, dtype=np.float32))
    batches = list(store.iter_embeddings(batch_size=2))
    assert [len(ids) for ids, _ in batches] == [2, 2, 1]
    all_vectors = np.concatenate([vectors for _, vectors in batches])
    np.testing.assert_array_equal(all_vectors[:, 0], np.arange(5, dtype=np.float32))
    assert sum(len(b) for b in store.iter_records(batch_size=3)) == 5


def test_update_embedding(store):
    created = store.insert(new_record("a"), np.zeros(4, dtype=np.float32))
    store.update_embedding(created.id, np.ones(2, dtype=np.float32))
    np.testing.assert_array_equal(store.get_embedding(created.id), np.ones(2))


def test_meta(store):
    assert store.get_meta("model_id") is None
    store.set_meta("model_id", "a")
    store.set_meta("model_id", "b")
    assert store.get_meta("model_id") == "b"
