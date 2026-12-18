import pytest

from image_search import cli
from image_search.engine import SearchEngine

from .conftest import LABELS, FakeEmbedder, make_image


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    path = tmp_path / "data"
    monkeypatch.setenv("IMAGE_SEARCH_DATA_DIR", str(path))
    monkeypatch.setattr(
        cli,
        "build_engine",
        lambda settings, **kw: SearchEngine(settings, FakeEmbedder(), LABELS, **kw),
    )
    return path


def open_engine(data_dir):
    from image_search.config import Settings

    return SearchEngine(Settings(data_dir=data_dir), FakeEmbedder(), LABELS)


def test_ingest_folder(tmp_path, data_dir, capsys):
    folder = tmp_path / "photos"
    (folder / "nested").mkdir(parents=True)
    (folder / "red.png").write_bytes(make_image("red"))
    (folder / "blue.jpg").write_bytes(make_image("blue", fmt="JPEG"))
    (folder / "notes.txt").write_text("not an image")
    (folder / "broken.png").write_bytes(b"broken")
    (folder / "nested" / "green.png").write_bytes(make_image("green"))

    assert cli.main(["ingest", str(folder)]) == 0
    assert "2 added, 0 already indexed, 1 failed" in capsys.readouterr().out

    assert cli.main(["ingest", "--recursive", str(folder)]) == 0
    assert "1 added, 2 already indexed, 1 failed" in capsys.readouterr().out

    engine = open_engine(data_dir)
    try:
        assert engine.count() == 3
    finally:
        engine.close()


def test_ingest_manifest(tmp_path, data_dir, capsys):
    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "shoe.png").write_bytes(make_image("red"))
    manifest = tmp_path / "catalog.csv"
    manifest.write_text(
        "path,title,source_url,tags\n"
        "img/shoe.png,Red runner,https://shop.example.com/shoe,shoes|running\n",
        encoding="utf-8",
    )
    assert cli.main(["ingest", "--manifest", str(manifest)]) == 0
    assert "1 added" in capsys.readouterr().out

    engine = open_engine(data_dir)
    try:
        record = engine.list(0, 1)[0]
    finally:
        engine.close()
    assert record.title == "Red runner"
    assert record.source_url == "https://shop.example.com/shoe"
    assert record.tags == ["shoes", "running"]


def test_ingest_rejects_bad_manifest(tmp_path, data_dir, capsys):
    manifest = tmp_path / "catalog.csv"
    manifest.write_text("file,title\nx.png,X\n", encoding="utf-8")
    assert cli.main(["ingest", "--manifest", str(manifest)]) == 2
    assert "path" in capsys.readouterr().err


def test_ingest_missing_path(tmp_path, data_dir):
    assert cli.main(["ingest", str(tmp_path / "nope")]) == 2


def test_reindex(tmp_path, data_dir, capsys):
    (tmp_path / "red.png").write_bytes(make_image("red"))
    cli.main(["ingest", str(tmp_path / "red.png")])
    assert cli.main(["reindex"]) == 0
    assert "done: 1 images embedded" in capsys.readouterr().out
