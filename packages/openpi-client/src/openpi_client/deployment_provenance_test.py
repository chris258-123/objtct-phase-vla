from __future__ import annotations

import json
from pathlib import Path

import pytest

from openpi_client import deployment_provenance as subject


def _write_manifest(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": subject.DEPLOYMENT_MANIFEST_SCHEMA,
                "status": "PASS",
                "manifest_sha256": "1" * 64,
                "serve_base_config": "pi05_libero",
                "code": {
                    "commit": "2" * 40,
                    "postflight_verified": True,
                    "tracked_diff_sha256": "3" * 64,
                },
                "sha256": {"formal_action_checkpoint_tree_sha256": "4" * 64},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def test_identity_binds_manifest_checkpoint_code_and_protocol(tmp_path: Path) -> None:
    manifest = tmp_path / "deployment_manifest.json"
    _write_manifest(manifest)

    identity = subject.deployment_identity(manifest)

    assert identity == {
        "schema": subject.DEPLOYMENT_IDENTITY_SCHEMA,
        "release_scope": "formal",
        "deployment_manifest_sha256": subject.sha256_file(manifest),
        "approved_training_manifest_sha256": "1" * 64,
        "formal_action_checkpoint_tree_sha256": "4" * 64,
        "code_fingerprint_sha256": subject.canonical_json_sha256(
            {
                "commit": "2" * 40,
                "postflight_verified": True,
                "tracked_diff_sha256": "3" * 64,
            }
        ),
        "serve_base_config": "pi05_libero",
        "protocol": {
            "matched_noise": subject.MATCHED_NOISE_PROTOCOL,
            "object_progress": subject.OBJECT_PROGRESS_PROTOCOL,
        },
    }


def test_connection_metadata_must_match_the_complete_identity(tmp_path: Path) -> None:
    manifest = tmp_path / "deployment_manifest.json"
    _write_manifest(manifest)
    identity = subject.deployment_identity(manifest)
    subject.validate_server_metadata({subject.SERVER_METADATA_KEY: identity}, identity)

    tampered = json.loads(json.dumps(identity))
    tampered["code_fingerprint_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="deployment identity"):
        subject.validate_server_metadata({subject.SERVER_METADATA_KEY: tampered}, identity)
    with pytest.raises(ValueError, match="deployment identity"):
        subject.validate_server_metadata({}, identity)


def test_manifest_or_code_mutation_changes_connection_identity(tmp_path: Path) -> None:
    manifest = tmp_path / "deployment_manifest.json"
    _write_manifest(manifest)
    released = subject.deployment_identity(manifest)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["code"]["commit"] = "5" * 40
    manifest.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    mutated = subject.deployment_identity(manifest)

    assert mutated["deployment_manifest_sha256"] != released["deployment_manifest_sha256"]
    assert mutated["code_fingerprint_sha256"] != released["code_fingerprint_sha256"]
    with pytest.raises(ValueError, match="deployment identity"):
        subject.validate_server_metadata({subject.SERVER_METADATA_KEY: released}, mutated)

