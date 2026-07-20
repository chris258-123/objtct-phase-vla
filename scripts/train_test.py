import dataclasses
import os
import pathlib

import ml_dtypes
import numpy as np
import pytest

os.environ["JAX_PLATFORMS"] = "cpu"

from openpi.training import config as _config

from . import train


def test_format_scalar_metrics_accepts_bfloat16_and_rejects_invalid_values():
    metrics = {
        "loss": np.asarray(1.25, dtype=np.float32),
        "torfa_residual_gate": np.asarray(0.125, dtype=ml_dtypes.bfloat16),
    }

    assert train._format_scalar_metrics(metrics) == "loss=1.2500, torfa_residual_gate=0.1250"  # noqa: SLF001

    with pytest.raises(ValueError, match="must be scalar"):
        train._format_scalar_metrics({"loss": np.ones(2, dtype=np.float32)})  # noqa: SLF001
    with pytest.raises(TypeError, match="must be numeric"):
        train._format_scalar_metrics({"loss": "invalid"})  # noqa: SLF001
    with pytest.raises(FloatingPointError, match="not finite"):
        train._format_scalar_metrics({"loss": np.asarray(np.nan)})  # noqa: SLF001


@pytest.mark.parametrize("config_name", ["debug"])
def test_train(tmp_path: pathlib.Path, config_name: str):
    config = dataclasses.replace(
        _config._CONFIGS_DICT[config_name],  # noqa: SLF001
        batch_size=2,
        checkpoint_base_dir=str(tmp_path / "checkpoint"),
        exp_name="test",
        overwrite=False,
        resume=False,
        num_train_steps=2,
        log_interval=1,
    )
    train.main(config)

    # test resuming
    config = dataclasses.replace(config, resume=True, num_train_steps=4)
    train.main(config)
