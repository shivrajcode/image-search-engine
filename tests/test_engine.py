import pytest

from image_search.engine import (
    InvalidInputError,
    ModelMismatchError,
    NewImage,
    SearchEngine,
    load_labels,
)
from image_search.images import CropBox, InvalidImageError

from .conftest import LABELS, FakeEmbedder, make_image, make_split_image


def add(engine, color, **kwargs):
    result = engine.add_image(NewImage(data=make_image(color), **kwargs))
    assert result.error is None, result.error
    return result.record


def test_added_image_is_stored_and_found(engine, settings):
    record = add(engine, "red", title="Red thing", tags=["Red", " red ", "Thing"])
    assert (settings.images_dir / record.filename).is_file()
    assert record.tags == ["red", "thing"]

    hits = engine.search_by_image(make_image("red"), k=5).hits
    assert hits[0].record.id == record.id
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


def test_search_ranks_by_visual_similarity(engine):
    red, blue = add(engine, "red"), add(engine, "blue")
    add(engine, "green")
    hits = engine.search_by_image(make_image((240, 10, 10)), k=3).hits
    assert hits[0].record.id == red.id
    assert hits[-1].record.id != red.id
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert engine.search_by_image(make_image("blue"), k=1).hits[0].record.id == blue.id


def test_region_search_uses_only_the_selected_region(engine):
    red, blue = add(engine, "red"), add(engine, "blue")
    query = make_split_image("red", "blue")
    left = engine.search_by_image(query, k=1, region=CropBox(0, 0, 0.5, 1)).hits[0]
    right = engine.search_by_image(query, k=1, region=CropBox(0.5, 0, 0.5, 1)).hits[0]
    assert (left.record.id, right.record.id) == (red.id, blue.id)


def test_image_search_recognizes_content(engine):
    labels = engine.search_by_image(make_image("green"), k=1).labels
    assert labels[0].label == "green"
    assert sum(label.score for label in labels) == pytest.approx(1.0, abs=1e-5)
    assert len(labels) == 3


def test_text_search(engine):
    red, _ = add(engine, "red"), add(engine, "blue")
    assert engine.search_by_text("a bright red product", k=1)[0].record.id == red.id
    with pytest.raises(InvalidInputError):
        engine.search_by_text("   ", k=1)


def test_similar_excludes_the_image_itself(engine):
    red, _ = add(engine, "red"), add(engine, (250, 20, 20))
    add(engine, "blue")
    hits = engine.similar_to(red.id, k=5)
    assert red.id not in [h.record.id for h in hits]
    assert len(hits) == 2
    assert engine.similar_to(999, k=5) is None


def test_duplicates_are_detected(engine):
    first = engine.add_image(NewImage(data=make_image("red")))
    again = engine.add_image(NewImage(data=make_image("red"), title="other"))
    assert first.created and not again.created
    assert again.record.id == first.record.id
    assert engine.count() == 1


def test_batch_handles_duplicates_and_failures_per_item(engine):
    results = engine.add_images(
        [
            NewImage(data=make_image("red")),
            NewImage(data=b"garbage"),
            NewImage(data=make_image("red")),
            NewImage(data=make_image("blue"), source_url="javascript:alert(1)"),
            NewImage(data=make_image("green")),
        ]
    )
    assert [r.created for r in results] == [True, False, False, False, True]
    assert results[2].record.id == results[0].record.id
    assert results[1].error and results[3].error
    assert engine.count() == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_url": "ftp://example.com/x"},
        {"source_url": "not a url"},
        {"title": "x" * 301},
        {"tags": ["x" * 65]},
        {"tags": [f"t{i}" for i in range(33)]},
    ],
)
def test_metadata_is_validated(engine, kwargs):
    result = engine.add_image(NewImage(data=make_image("red"), **kwargs))
    assert result.record is None and result.error


def test_invalid_query_image_raises(engine):
    with pytest.raises(InvalidImageError):
        engine.search_by_image(b"nope", k=1)


def test_delete_removes_image_everywhere(engine, settings):
    red, blue = add(engine, "red"), add(engine, "blue")
    assert engine.delete(red.id)
    assert not engine.delete(red.id)
    assert not (settings.images_dir / red.filename).exists()
    assert [h.record.id for h in engine.search_by_image(make_image("red"), k=5).hits] == [blue.id]


def test_catalog_survives_restart(engine, settings):
    red = add(engine, "red")
    engine.close()
    reopened = SearchEngine(settings, FakeEmbedder(), LABELS)
    try:
        assert reopened.search_by_image(make_image("red"), k=1).hits[0].record.id == red.id
    finally:
        reopened.close()


def test_model_change_requires_reindex(engine, settings):
    add(engine, "red")
    engine.close()
    with pytest.raises(ModelMismatchError):
        SearchEngine(settings, FakeEmbedder("fake/2"), LABELS)

    embedder = FakeEmbedder("fake/2")
    stale = SearchEngine(settings, embedder, LABELS, allow_model_change=True)
    try:
        with pytest.raises(ModelMismatchError):
            stale.search_by_text("red", k=1)
        assert stale.reindex() == 1
        assert embedder.image_calls == 1
        assert stale.search_by_text("red", k=1)
    finally:
        stale.close()

    SearchEngine(settings, FakeEmbedder("fake/2"), LABELS).close()


def test_empty_catalog_may_switch_models(settings):
    SearchEngine(settings, FakeEmbedder("fake/1"), LABELS).close()
    SearchEngine(settings, FakeEmbedder("fake/2"), LABELS).close()


def test_reindex_refuses_when_files_are_missing(engine, settings):
    red = add(engine, "red")
    (settings.images_dir / red.filename).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        engine.reindex()


def test_k_is_clamped(engine, settings):
    for color in ("red", "green", "blue"):
        add(engine, color)
    assert len(engine.search_by_text("red", k=0)) == 1
    assert len(engine.search_by_text("red", k=10_000)) == 3


def test_load_labels(tmp_path):
    builtin = load_labels()
    assert "dog" in builtin and len(builtin) == len(set(builtin)) > 100
    custom = tmp_path / "labels.txt"
    custom.write_text("# comment\nsneaker\n\nsneaker\n boot \n", encoding="utf-8")
    assert load_labels(custom) == ["sneaker", "boot"]
