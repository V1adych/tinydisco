from pathlib import Path

import mlflow
import orbax.checkpoint as ocp
from flax import nnx


def save_checkpoint(directory: str, step: int, model: nnx.Module) -> Path:
    # orbax requires absolute paths
    path = (Path(directory) / str(step)).absolute()
    with ocp.StandardCheckpointer() as ckptr:
        ckptr.save(path, nnx.state(model))
    return path


def fetch_checkpoint(name: str) -> tuple[Path, int]:
    """Load a local step directory or runs:/<run_id>/checkpoints/<step>."""
    path = Path(name)
    if name.startswith("runs:/"):
        path = Path(mlflow.artifacts.download_artifacts(artifact_uri=name))
    if not path.is_dir():
        raise FileNotFoundError(f"Expected a checkpoint directory or MLflow runs:/ URI, got {name!r}")
    return path, int(path.name)


def load_checkpoint(path: str, model: nnx.Module):
    """Restores params saved by save_checkpoint into an already constructed model."""
    with ocp.StandardCheckpointer() as ckptr:
        state = ckptr.restore(Path(path).absolute(), nnx.state(model))
    nnx.update(model, state)
