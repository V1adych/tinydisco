import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import mlflow
import numpy as np


class Logger:
    """Print a summary and optionally send all metrics and checkpoints to MLflow."""

    def __init__(self, run=None):
        self.run = run
        self.pending = None
        self.start_time = time.perf_counter()

    @classmethod
    @contextmanager
    def start(cls, cfg, name: str):
        if not cfg.track:
            yield cls()
            return
        mlflow.set_experiment(cfg.experiment)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(asdict(cfg))
            logger = cls(run)
            try:
                yield logger
            finally:
                if logger.pending:
                    logger.pending.wait()

    def log(self, step: int, metrics: dict[str, float], console: list[str] | None = None):
        metrics = {k: float(np.asarray(v)) for k, v in metrics.items()}
        if self.run is not None:
            if self.pending:
                self.pending.wait()
            self.pending = mlflow.log_metrics(metrics, step=step, synchronous=False)
        shown = console if console is not None else [k for k in metrics if not k.startswith("achievements/")]
        print(f"[{time.perf_counter() - self.start_time:7.0f}s] step {step:,}  " + "  ".join(f"{k}={metrics[k]:.4g}" for k in shown), flush=True)

    def upload_checkpoint(self, path: Path, step: int):
        if self.run is not None:
            # Finish the upload before the GPU instance can self-destruct.
            dest = f"checkpoints/{step}"
            mlflow.log_artifacts(str(path), artifact_path=dest)
            print(f"Checkpoint saved to runs:/{self.run.info.run_id}/{dest}", flush=True)
