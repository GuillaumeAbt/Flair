"""Where things live on disk.

Everything sits next to the collector database: `data/vinted.sqlite` by default, with the other databases, the
image folder, the feature cache and the evaluation sets beside it. Two environment variables move it:
`FLAIR_DATA` (the data folder, default `data`) and `FLAIR_DB` (the collector database itself).
Each command still accepts its own `--db`, `--agent-db`, `--emb` and `--images` overrides.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SOURCE = "vinted"
DB_NAME = "vinted.sqlite"


@dataclass(frozen=True)
class Paths:
    """Every path derived from the collector database; the file names are defined here and nowhere else."""

    db: Path

    @classmethod
    def default(cls) -> Paths:
        return cls(Path(os.environ.get("FLAIR_DB") or Path(os.environ.get("FLAIR_DATA", "data")) / DB_NAME))

    @classmethod
    def in_dir(cls, data: Path) -> Paths:
        return cls(Path(data) / DB_NAME)

    @property
    def data(self) -> Path:
        return self.db.parent

    @property
    def agent_db(self) -> Path:
        return self.data / "agent.sqlite"

    @property
    def embeddings(self) -> Path:
        return self.data / "embeddings.sqlite"

    @property
    def images(self) -> Path:
        return self.data / "images"

    @property
    def features_cache(self) -> Path:
        return self.data / "price_features_v1.pkl"

    @property
    def pricer(self) -> Path:
        return self.data / "pricer.pkl"

    @property
    def mlflow_uri(self) -> str:
        return f"sqlite:///{self.data.resolve()}/mlflow.db"

    @property
    def eval(self) -> Path:
        return self.data / "eval"

    @property
    def silver(self) -> Path:
        return self.data / "silver"
