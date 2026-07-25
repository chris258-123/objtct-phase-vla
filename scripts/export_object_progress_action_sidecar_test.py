from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _subject():
    source = ast.parse(
        Path(__file__).with_name("export_object_progress_action_sidecar.py").read_text(encoding="utf-8-sig")
    )
    nodes = [node for node in source.body if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    nodes.extend(
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == "_episode_name_map"
    )
    namespace = {"np": np}
    exec(compile(ast.Module(nodes, type_ignores=[]), __file__, "exec"), namespace)
    return namespace["_episode_name_map"]


def test_episode_name_map_uses_canonical_proprio_names():
    sources = SimpleNamespace(
        episode_ranges={0: np.asarray([0, 1], dtype=np.int64)},
        source_rows=np.asarray([10, 11], dtype=np.int64),
        legacy_episode_indices=np.asarray([0] * 10 + [1, 1], dtype=np.int64),
        episode_names=np.asarray(["libero_10_oc/0004", "libero_10_oc/0005"]),
        sidecar_rows=np.asarray([0, 1], dtype=np.int64),
        sidecar=SimpleNamespace(sample_ids=["other_task/demo_a/0", "other_task/demo_a/1"]),
    )

    assert _subject()(sources) == {"libero_10_oc/0005": 0}
