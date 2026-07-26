from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest


source = ast.parse(
    Path(__file__).with_name("train_object_progress_proposal_detector.py").read_text(encoding="utf-8-sig")
)
nodes = [node for node in source.body if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
nodes += [
    node
    for node in source.body
    if isinstance(node, ast.FunctionDef) and node.name == "deployment_refit_population"
]
namespace = {"np": np}
exec(compile(ast.Module(nodes, type_ignores=[]), __file__, "exec"), namespace)
deployment_refit_population = namespace["deployment_refit_population"]


def test_deployment_refit_population_uses_every_episode_at_stride_three():
    proprio = {"frame_indices": np.asarray([0, 1, 2, 3, 0, 1, 2], dtype=np.int64)}
    names, rows = deployment_refit_population(
        proprio,
        ["suite/0000", "suite/0001"],
        max_train_rows=None,
        max_eval_rows=None,
    )

    assert names == ["suite/0000", "suite/0001"]
    np.testing.assert_array_equal(rows, np.asarray([0, 3, 4], dtype=np.int64))


@pytest.mark.parametrize("field", ["max_train_rows", "max_eval_rows"])
def test_deployment_refit_population_rejects_truncation(field):
    limits = {"max_train_rows": None, "max_eval_rows": None, field: 1}

    with pytest.raises(ValueError, match="cannot truncate"):
        deployment_refit_population(
            {"frame_indices": np.asarray([0], dtype=np.int64)},
            ["suite/0000"],
            **limits,
        )
