from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

try:
    import train_object_progress as subject
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    source = ast.parse(Path(__file__).with_name("train_object_progress.py").read_text(encoding="utf-8-sig"))
    nodes = [node for node in source.body if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    nodes += [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"source_episode_name_map", "deployment_refit_population"}
    ]
    namespace = {"np": np}
    exec(compile(ast.Module(nodes, type_ignores=[]), __file__, "exec"), namespace)
    subject = SimpleNamespace(**namespace)


def test_source_episode_name_map_uses_canonical_proprio_names():
    sources = SimpleNamespace(
        episode_ranges={0: np.asarray([0, 1], dtype=np.int64)},
        source_rows=np.asarray([10, 11], dtype=np.int64),
        legacy_episode_indices=np.asarray([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64),
        episode_names=np.asarray(["suite/0004", "suite/0005"]),
        sidecar_rows=np.asarray([0, 1], dtype=np.int64),
        sidecar=SimpleNamespace(sample_ids=["other_task/demo_a/000000", "other_task/demo_a/000001"]),
    )

    assert subject.source_episode_name_map(sources) == {"suite/0005": 0}


def test_deployment_refit_population_uses_every_authenticated_episode():
    sources = SimpleNamespace(
        episode_ranges={
            0: np.asarray([0, 1], dtype=np.int64),
            1: np.asarray([2], dtype=np.int64),
            2: np.asarray([3, 4], dtype=np.int64),
        },
        source_rows=np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        legacy_episode_indices=np.asarray([0, 0, 1, 2, 2], dtype=np.int64),
        episode_names=np.asarray(["suite/0000", "suite/0001", "suite/0002"]),
    )

    names, episode_ids = subject.deployment_refit_population(sources)

    assert names == ["suite/0000", "suite/0001", "suite/0002"]
    assert episode_ids == [0, 1, 2]
