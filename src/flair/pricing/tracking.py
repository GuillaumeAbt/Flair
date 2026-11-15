"""MLflow glue shared by the price and sale-speed runs. MLflow is imported lazily."""

from __future__ import annotations

from pathlib import Path


def experiment(uri: str, name: str):
    """MLflow pointed at the experiment `name` (created if needed, artifacts next to the tracking database)."""
    import mlflow

    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(name) is None:
        root = Path(uri.removeprefix("sqlite:///")).parent / "mlartifacts"
        mlflow.create_experiment(name, artifact_location=root.resolve().as_uri())
    mlflow.set_experiment(name)
    return mlflow
