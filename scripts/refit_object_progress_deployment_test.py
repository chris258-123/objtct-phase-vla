from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace


try:
    import refit_object_progress_deployment as subject
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    source = ast.parse(
        Path(__file__).with_name("refit_object_progress_deployment.py").read_text(encoding="utf-8-sig")
    )
    node = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "episode_set_sha256")

    def episode_sha256(episodes):
        return sha256(("\n".join(episodes) + "\n").encode()).hexdigest()

    namespace = {"episode_sha256": episode_sha256}
    exec(compile(ast.Module([node], type_ignores=[]), __file__, "exec"), namespace)
    subject = SimpleNamespace(episode_set_sha256=namespace["episode_set_sha256"])


def test_episode_set_fingerprint_is_order_independent():
    assert subject.episode_set_sha256(["b", "a"]) == subject.episode_set_sha256(["a", "b"])
    assert subject.episode_set_sha256(["a", "b"]) != subject.episode_set_sha256(["a", "c"])
