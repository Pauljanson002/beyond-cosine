import wandb
from torch.utils.tensorboard import SummaryWriter
import json
from pathlib import Path
from typing import Dict, Any, Optional


class SingletonType(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(SingletonType, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


class Logger(metaclass=SingletonType):
    def __init__(self):
        self._project_name = None
        self._experiment_name = None
        self._log_dir = None
        self._config = None
        self._tb_writer = None
        self._json_log = []
        self._json_log_path = None
        self._step = 0

    def init(
        self,
        project_name: str,
        experiment_name: str,
        log_dir: str,
        config: Optional[Dict[str, Any]] = None,
    ):
        self._project_name = project_name
        self._experiment_name = experiment_name
        self._log_dir = Path(log_dir)
        self._config = config or {}
        self._step = 0  # Reset step counter

        # Initialize wandb
        wandb.init(
            project=project_name,
            name=experiment_name,
            config=self._config,
            mode="disabled",
            dir=log_dir,
        )

        # Initialize TensorBoard
        self._tb_writer = SummaryWriter(log_dir=str(self._log_dir / "tensorboard"))

        # Initialize JSON logger
        self._json_log = []
        self._json_log_path = self._log_dir / f"{experiment_name}_log.json"

        # Dump config as JSON
        config_json_path = self._log_dir / f"{self._experiment_name}_config.json"
        with open(config_json_path, "w") as f:
            json.dump(vars(self._config), f, indent=2)

    def log(self, data: Dict[str, Any], step: Optional[int] = None):
        if self._project_name is None:
            raise RuntimeError("Logger not initialized. Call init() first.")

        # Use provided step or internal step
        current_step = step if step is not None else self._step

        # Log to wandb
        wandb.log(data)

        # Log to TensorBoard
        for key, value in data.items():
            self._tb_writer.add_scalar(key, value, global_step=current_step)

        # Log to JSON
        log_entry = {"step": current_step, **data}
        self._json_log.append(log_entry)

        # Increment internal step if no step was provided
        if step is None:
            self._step += 1

    def save_json_log(self):
        if self._json_log_path:
            with open(self._json_log_path, "w") as f:
                json.dump(self._json_log, f, indent=2)

    def finish(self):
        if self._project_name is None:
            return

        wandb.finish()
        if self._tb_writer:
            self._tb_writer.close()
        self.save_json_log()

        # Reset all variables
        self._project_name = None
        self._experiment_name = None
        self._log_dir = None
        self._config = None
        self._tb_writer = None
        self._json_log = []
        self._json_log_path = None
        self._step = 0

    def get_current_step(self):
        return self._step

    def set_step(self, step: int):
        self._step = step


# Example usage (if this file is run directly)
if __name__ == "__main__":
    logger = Logger()
    logger.init("MAE_Continual_Learning", "Experiment_1", "./logs")

    # Log some metrics
    for i in range(100):
        logger.log({"loss": 0.1 * i, "accuracy": i})  # No need to provide step

    # Finish logging
    logger.finish()
