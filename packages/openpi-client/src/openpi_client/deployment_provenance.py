"""Authenticated deployment identity shared by serving and evaluation clients."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

DEPLOYMENT_MANIFEST_SCHEMA = "object_progress_deployment_refit_v1"
DEPLOYMENT_IDENTITY_SCHEMA = "object_progress_deployment_identity_v1"
SERVER_METADATA_KEY = "object_progress_deployment"
OBJECT_PROGRESS_PROTOCOL = "object_progress_online_v2"
MATCHED_NOISE_PROTOCOL = "stage3e_matched_noise_v1"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def deployment_identity(manifest_path: str | Path) -> dict[str, Any]:
    """Derive the only candidate identity accepted by the rollout transport."""

    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Deployment manifest does not exist: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("Deployment manifest root must be an object")
    is_formal = manifest.get("schema") == DEPLOYMENT_MANIFEST_SCHEMA and manifest.get("status") == "PASS"
    is_milestone = (
        manifest.get("schema") == "object_progress_milestone_refit_v1"
        and manifest.get("status") == "EXPLORATORY_PASS"
        and manifest.get("release_scope") == "milestone_exploratory"
    )
    if not is_formal and not is_milestone:
        raise ValueError("Deployment manifest is not an authenticated release")
    hashes = manifest.get("sha256")
    code = manifest.get("code")
    if not isinstance(hashes, dict):
        raise TypeError("Deployment manifest has no artifact hashes")
    if not isinstance(code, dict) or code.get("postflight_verified") is not True:
        raise ValueError("Deployment manifest code fingerprint is not postflight verified")
    base_config = manifest.get("serve_base_config")
    if not isinstance(base_config, str) or not base_config:
        raise ValueError("Deployment manifest has no serving base config")
    checkpoint_tree_key = (
        "formal_action_checkpoint_tree_sha256" if is_formal else "milestone_action_checkpoint_tree_sha256"
    )
    return {
        "schema": DEPLOYMENT_IDENTITY_SCHEMA,
        "release_scope": manifest.get("release_scope", "formal"),
        "deployment_manifest_sha256": sha256_file(path),
        "approved_training_manifest_sha256": _require_sha256(
            manifest.get("manifest_sha256"), "Approved training manifest identity"
        ),
        "formal_action_checkpoint_tree_sha256": _require_sha256(
            hashes.get(checkpoint_tree_key), "Action checkpoint tree identity"
        ),
        "code_fingerprint_sha256": canonical_json_sha256(code),
        "serve_base_config": base_config,
        "protocol": {
            "matched_noise": MATCHED_NOISE_PROTOCOL,
            "object_progress": OBJECT_PROGRESS_PROTOCOL,
        },
    }


def validate_server_metadata(metadata: Any, expected_identity: dict[str, Any]) -> None:
    """Reject a server before inference unless its release identity is exact."""

    if not isinstance(metadata, dict):
        raise TypeError("Policy server metadata must be an object")
    observed = metadata.get(SERVER_METADATA_KEY)
    if observed != expected_identity:
        raise ValueError("Policy server deployment identity differs from the authenticated manifest")
