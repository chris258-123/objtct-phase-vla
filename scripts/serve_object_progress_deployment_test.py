from __future__ import annotations

import asyncio
import ast
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from openpi_client import deployment_provenance
from openpi_client import websocket_client_policy
import pytest
import serve_object_progress_deployment as subject
import serve_object_progress_online
import websockets.asyncio.server

from openpi.serving import websocket_policy_server


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_online_server_accepts_authenticated_namespace_handoff():
    parameter = inspect.signature(serve_object_progress_online.main).parameters["args"]
    assert parameter.default is None

    source = ast.parse(Path(subject.__file__).read_text(encoding="utf-8-sig"))
    namespaces = [
        node
        for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Namespace"
    ]
    handoff_fields = {keyword.arg for keyword in namespaces[-1].keywords}
    assert {"deployment_manifest", "skip_provenance_checks"} <= handoff_fields


def _fixture(tmp_path: Path) -> tuple[dict, dict, dict, dict]:
    checkpoint = tmp_path / "checkpoint" / "34999"
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "_CHECKPOINT_METADATA").write_text('{"commit_timestamp_nsecs": 1}', encoding="utf-8")
    (checkpoint / "params").mkdir(exist_ok=True)
    (checkpoint / "train_state").mkdir(exist_ok=True)
    (checkpoint / "params" / "_METADATA").write_text("{}", encoding="utf-8")
    (checkpoint / "train_state" / "_METADATA").write_text("{}", encoding="utf-8")

    scripts = tmp_path / "repo" / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    lockfile = scripts.parent / "uv.lock"
    lockfile.write_text("lock", encoding="utf-8")
    worker = scripts / "object_progress_torch_worker.py"
    worker.write_text("worker", encoding="utf-8")
    torch_python = tmp_path / "torch-python"
    jax_python = tmp_path / "jax-python"
    torch_python.write_bytes(b"torch")
    jax_python.write_bytes(b"jax")
    worker_dir = tmp_path / "deployment" / "worker"
    code = {
        "commit": "a" * 40,
        "status_porcelain_v1_sha256": "b" * 64,
        "tracked_diff_sha256": "c" * 64,
        "untracked_files_sha256": {},
        "allowed_dirty_files_sha256": {"uv.lock": _file_sha256(lockfile)},
        "postflight_verified": True,
    }
    assets = {
        "formal_action_checkpoint": str(checkpoint),
        "torch_worker": str(worker),
        "proposal_code_dir": str(scripts),
        "worker_dir": str(worker_dir),
    }
    hashes = {
        "formal_action_checkpoint_tree_sha256": subject.sha256_tree(checkpoint),
        "formal_action_checkpoint_metadata": _file_sha256(checkpoint / "_CHECKPOINT_METADATA"),
        "torch_worker": _file_sha256(worker),
    }
    manifest = {
        "schema": "object_progress_deployment_refit_v1",
        "status": "PASS",
        "runtime_preflight": {
            "torch": {"executable": str(torch_python), "executable_sha256": _file_sha256(torch_python)},
            "jax": {"executable": str(jax_python), "executable_sha256": _file_sha256(jax_python)},
        },
        "serve_base_config": "pi05_libero",
        "code": code,
    }
    return manifest, assets, hashes, {
        "checkpoint": checkpoint,
        "worker": worker,
        "worker_dir": worker_dir,
        "torch_python": torch_python,
        "jax_python": jax_python,
        "code": code,
    }


def _validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    manifest, assets, hashes, paths = _fixture(tmp_path)
    monkeypatch.setattr(
        subject,
        "code_fingerprint",
        lambda _worktree: {
            key: paths["code"][key]
            for key in ("commit", "status_porcelain_v1_sha256", "tracked_diff_sha256", "untracked_files_sha256")
        },
    )
    values = {
        "checkpoint_dir": paths["checkpoint"],
        "torch_python": paths["torch_python"],
        "torch_worker": paths["worker"],
        "worker_dir": paths["worker_dir"],
        "base_config": "pi05_libero",
        "current_python": paths["jax_python"],
    }
    values.update(overrides)
    subject.validate_manifest_bindings(manifest, assets, hashes, **values)


def test_checkpoint_path_mismatch_is_rejected(tmp_path, monkeypatch):
    other = tmp_path / "other-checkpoint"
    other.mkdir()
    with pytest.raises(ValueError, match="checkpoint-dir"):
        _validate(tmp_path, monkeypatch, checkpoint_dir=other)


def test_milestone_checkpoint_is_authenticated(tmp_path, monkeypatch):
    manifest, assets, hashes, paths = _fixture(tmp_path)
    manifest.update(
        schema="object_progress_milestone_refit_v1",
        status="EXPLORATORY_PASS",
        release_scope="milestone_exploratory",
    )
    assets["milestone_action_checkpoint"] = assets.pop("formal_action_checkpoint")
    hashes["milestone_action_checkpoint_tree_sha256"] = hashes.pop("formal_action_checkpoint_tree_sha256")
    hashes["milestone_action_checkpoint_metadata"] = hashes.pop("formal_action_checkpoint_metadata")
    monkeypatch.setattr(
        subject,
        "code_fingerprint",
        lambda _worktree: {
            key: paths["code"][key]
            for key in ("commit", "status_porcelain_v1_sha256", "tracked_diff_sha256", "untracked_files_sha256")
        },
    )

    subject.validate_manifest_bindings(
        manifest,
        assets,
        hashes,
        checkpoint_dir=paths["checkpoint"],
        torch_python=paths["torch_python"],
        torch_worker=paths["worker"],
        worker_dir=paths["worker_dir"],
        base_config="pi05_libero",
        current_python=paths["jax_python"],
    )


def test_checkpoint_tree_and_worker_hashes_are_authenticated(tmp_path, monkeypatch):
    manifest, assets, hashes, paths = _fixture(tmp_path)
    monkeypatch.setattr(subject, "code_fingerprint", lambda _worktree: paths["code"] | {"postflight_verified": True})
    (paths["checkpoint"] / "params" / "payload").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint tree hash"):
        subject.validate_manifest_bindings(
            manifest,
            assets,
            hashes,
            checkpoint_dir=paths["checkpoint"],
            torch_python=paths["torch_python"],
            torch_worker=paths["worker"],
            worker_dir=paths["worker_dir"],
            base_config="pi05_libero",
            current_python=paths["jax_python"],
        )

    manifest, assets, hashes, paths = _fixture(tmp_path)
    monkeypatch.setattr(subject, "code_fingerprint", lambda _worktree: paths["code"] | {"postflight_verified": True})
    paths["worker"].write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Torch worker hash"):
        subject.validate_manifest_bindings(
            manifest,
            assets,
            hashes,
            checkpoint_dir=paths["checkpoint"],
            torch_python=paths["torch_python"],
            torch_worker=paths["worker"],
            worker_dir=paths["worker_dir"],
            base_config="pi05_libero",
            current_python=paths["jax_python"],
        )


def test_worker_path_mismatch_is_rejected(tmp_path, monkeypatch):
    other = tmp_path / "other-worker.py"
    other.write_text("wrong", encoding="utf-8")
    with pytest.raises(ValueError, match="torch-worker"):
        _validate(tmp_path, monkeypatch, torch_worker=other)


def test_worker_dir_mismatch_is_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="worker-dir"):
        _validate(tmp_path, monkeypatch, worker_dir=tmp_path / "wrong-worker")


def test_runtime_and_config_mismatch_are_rejected(tmp_path, monkeypatch):
    other_python = tmp_path / "other-python"
    other_python.write_bytes(b"other")
    with pytest.raises(ValueError, match="torch-python"):
        _validate(tmp_path, monkeypatch, torch_python=other_python)
    with pytest.raises(ValueError, match="base-config"):
        _validate(tmp_path, monkeypatch, base_config="pi05_libero_matched_flow")


def test_code_fingerprint_drift_is_rejected(tmp_path, monkeypatch):
    manifest, assets, hashes, paths = _fixture(tmp_path)
    monkeypatch.setattr(subject, "code_fingerprint", lambda _worktree: {"commit": "different"})
    with pytest.raises(ValueError, match="code worktree"):
        subject.validate_manifest_bindings(
            manifest,
            assets,
            hashes,
            checkpoint_dir=paths["checkpoint"],
            torch_python=paths["torch_python"],
            torch_worker=paths["worker"],
            worker_dir=paths["worker_dir"],
            base_config="pi05_libero",
            current_python=paths["jax_python"],
        )


class _EchoPolicy:
    def infer(self, observation):
        return {"echo": observation["value"], "actions": np.zeros((1, 7), dtype=np.float32)}

    def reset(self):
        pass


def test_authenticated_identity_crosses_the_websocket_metadata_transport(tmp_path):
    manifest_path = tmp_path / "deployment_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": deployment_provenance.DEPLOYMENT_MANIFEST_SCHEMA,
                "status": "PASS",
                "manifest_sha256": "1" * 64,
                "serve_base_config": "pi05_libero",
                "code": {"commit": "2" * 40, "postflight_verified": True},
                "sha256": {"formal_action_checkpoint_tree_sha256": "3" * 64},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    identity = deployment_provenance.deployment_identity(manifest_path)

    async def exercise_transport() -> None:
        server = websocket_policy_server.WebsocketPolicyServer(
            _EchoPolicy(),
            metadata={deployment_provenance.SERVER_METADATA_KEY: identity},
        )
        async with websockets.asyncio.server.serve(
            server._handler,  # noqa: SLF001
            "127.0.0.1",
            0,
            compression=None,
            max_size=None,
        ) as transport:
            port = transport.sockets[0].getsockname()[1]
            client = await asyncio.to_thread(
                websocket_client_policy.WebsocketClientPolicy,
                "127.0.0.1",
                port,
            )
            deployment_provenance.validate_server_metadata(client.get_server_metadata(), identity)
            response = await asyncio.to_thread(client.infer, {"value": 17})
            assert response["echo"] == 17
            await asyncio.to_thread(client._ws.close)  # noqa: SLF001

    asyncio.run(exercise_transport())
