from pathlib import Path

from flair.config import Paths


def test_everything_derives_from_the_database_folder():
    p = Paths(Path("somewhere/vinted.sqlite"))
    assert p.agent_db == Path("somewhere/agent.sqlite")
    assert p.embeddings == Path("somewhere/embeddings.sqlite")
    assert p.features_cache == Path("somewhere/price_features_v1.pkl")
    assert p.pricer == Path("somewhere/pricer.pkl")
    assert p.eval == Path("somewhere/eval") and p.silver == Path("somewhere/silver")
    assert Paths.in_dir(Path("somewhere")) == p


def test_environment_moves_the_data_folder(monkeypatch):
    monkeypatch.delenv("FLAIR_DB", raising=False)
    monkeypatch.setenv("FLAIR_DATA", "elsewhere")
    assert Paths.default().db == Path("elsewhere/vinted.sqlite")
    monkeypatch.setenv("FLAIR_DB", "custom.sqlite")
    assert Paths.default().db == Path("custom.sqlite")


def test_mlflow_uri_points_at_the_data_folder(tmp_path):
    assert Paths(tmp_path / "vinted.sqlite").mlflow_uri == f"sqlite:///{tmp_path.resolve()}/mlflow.db"
