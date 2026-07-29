"""Online policy wrapper for causal object-progress conditioning."""

from __future__ import annotations

import atexit
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any, Protocol

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.policies import policy as _policy
from openpi.shared import image_tools
from openpi.training.object_progress_online import CAMERA_ORDER
from openpi.training.object_progress_online import FEATURE_DIM
from openpi.training.object_progress_online import GEOMETRY_DIM
from openpi.training.object_progress_online import HISTORY
from openpi.training.object_progress_online import MAX_SLOTS
from openpi.training.object_progress_online import PROPRIO_DIM
from openpi.training.progress_sidecar import PHASE_NAMES
from openpi.training.progress_sidecar import ROLE_NAMES

PROTOCOL_VERSION = "object_progress_online_v2"
SOURCE_ORIENTATION = "libero_canonical_unflipped"
ACTION_INPUT_ORIENTATIONS = ("training_horizontal_flip", "canonical_unflipped")
PROTOCOL_FIELDS = {
    "version",
    "episode_id",
    "reset",
    "request_index",
    "decode_action",
    "previous_action",
    "previous_action_valid",
    "camera_order",
    "source_orientation",
    "history",
}
HISTORY_FIELDS = {"base", "wrist", "state", "valid"}
OUTPUT_SPECS = {
    "progress_phase_probabilities": ((4,), np.dtype(np.float32)),
    "progress_role_probabilities": ((3, MAX_SLOTS + 1), np.dtype(np.float32)),
    "progress_visual_slots": ((MAX_SLOTS, FEATURE_DIM), np.dtype(np.float32)),
    "progress_geometry": ((MAX_SLOTS, GEOMETRY_DIM), np.dtype(np.float32)),
    "progress_slot_mask": ((MAX_SLOTS,), np.dtype(np.bool_)),
}


def _normalize_prompt(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def _uint8_image(value: Any, *, name: str, shape: tuple[int, int, int] | None = None) -> np.ndarray:
    image = np.asarray(value)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name} must be an HWC uint8 RGB image, got {image.shape}/{image.dtype}")
    if shape is not None and image.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {image.shape}")
    return image


def _progress_summary(progress: dict[str, np.ndarray]) -> dict[str, Any]:
    """Expose bounded ObjectProgress diagnostics without returning feature tensors."""

    phase = np.asarray(progress["progress_phase_probabilities"])
    phase_index = int(np.argmax(phase))
    roles = np.asarray(progress["progress_role_probabilities"])
    role_assignments = []
    for role_index, row in enumerate(roles):
        slot = int(np.argmax(row))
        role_assignments.append(
            {
                "role": ROLE_NAMES[role_index] if role_index < len(ROLE_NAMES) else str(role_index),
                "slot": None if slot == MAX_SLOTS else slot,
                "confidence": float(row[slot]),
            }
        )
    mask = np.asarray(progress["progress_slot_mask"], dtype=np.bool_)
    return {
        "phase": {
            "argmax": phase_index,
            "label": PHASE_NAMES[phase_index] if phase_index < len(PHASE_NAMES) else None,
            "confidence": float(phase[phase_index]),
        },
        "role": {"assignments": role_assignments},
        "slots": {
            "active_count": int(mask.sum()),
            "active_indices": np.flatnonzero(mask).astype(np.int64).tolist(),
        },
    }


@nnx.jit
def _embed_images(model, images):
    resized = image_tools.resize_with_pad(images, 224, 224)
    normalized = resized.astype(jnp.float32) / 127.5 - 1.0
    tokens, _ = model.PaliGemma.img(normalized, train=False)
    return tokens, jnp.mean(tokens, axis=1)


class SiglipHistoryEncoder:
    """Uses the action policy's frozen pi0.5/SigLIP encoder."""

    def __init__(self, model) -> None:
        self.model = model

    def __call__(self, base: np.ndarray, wrist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base_tokens, base_pooled = _embed_images(self.model, jnp.asarray(base))
        _, wrist_pooled = _embed_images(self.model, jnp.asarray(wrist))
        jax.block_until_ready(wrist_pooled)
        visual_history = np.stack((np.asarray(base_pooled), np.asarray(wrist_pooled)), axis=1)
        if visual_history.shape != (HISTORY, len(CAMERA_ORDER), FEATURE_DIM):
            raise ValueError(f"Unexpected pi0.5 pooled-history shape: {visual_history.shape}")
        patch_tokens = np.asarray(base_tokens[-1])
        if patch_tokens.shape != (256, FEATURE_DIM):
            raise ValueError(f"Unexpected current pi0.5 patch-token shape: {patch_tokens.shape}")
        return (
            visual_history.astype(np.float16).astype(np.float32),
            patch_tokens.astype(np.float32),
        )


class ObjectProgressWorker(Protocol):
    def step(self, request: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...

    def reset(self) -> None: ...

    def close(self) -> None: ...


class PersistentObjectProgressWorker:
    """Line-delimited control channel around a persistent CUDA Torch worker."""

    def __init__(self, command: list[str], *, work_dir: str | Path) -> None:
        root = Path(work_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="object_progress_online_", dir=root))
        self.stderr_handle = (self.directory / "worker.stderr.log").open("a", encoding="utf-8")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_handle,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        self._serial = 0
        ready = self._read()
        if ready.get("status") != "READY":
            self.close()
            raise RuntimeError(f"Object-progress worker failed to start: {ready}")
        atexit.register(self.close)

    def _read(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Object-progress worker exited with {self.process.poll()}")
        response = json.loads(line)
        if response.get("status") not in {"READY", "PASS"}:
            raise RuntimeError(f"Object-progress worker failed: {response}")
        return response

    def _command(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"Object-progress worker exited with {self.process.returncode}")
            assert self.process.stdin is not None
            self.process.stdin.write(json.dumps(payload, sort_keys=True) + "\n")
            self.process.stdin.flush()
            return self._read()

    def step(self, request: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        serial = self._serial
        self._serial += 1
        input_path = self.directory / f"input_{serial:08d}.npz"
        output_path = self.directory / f"output_{serial:08d}.npz"
        np.savez(input_path, **arrays)
        try:
            payload = {
                "command": "step",
                "input": str(input_path),
                "output": str(output_path),
                **request,
            }
            self._command(payload)
            with np.load(output_path, allow_pickle=False) as archive:
                if set(archive.files) != set(OUTPUT_SPECS):
                    raise ValueError(f"Worker output schema differs: {set(archive.files)}")
                result = {name: np.asarray(archive[name]) for name in OUTPUT_SPECS}
            for name, (shape, dtype) in OUTPUT_SPECS.items():
                value = result[name]
                if value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"Worker {name} has {value.shape}/{value.dtype}, expected {shape}/{dtype}")
                if dtype != np.bool_ and not np.all(np.isfinite(value)):
                    raise ValueError(f"Worker {name} contains non-finite values")
            probabilities = result["progress_role_probabilities"]
            if np.any(probabilities < 0) or np.any(probabilities > 1):
                raise ValueError("Worker role probabilities must be in [0,1]")
            if not np.allclose(probabilities.sum(axis=-1), 1.0, atol=2e-3, rtol=0):
                raise ValueError("Worker role probabilities are not normalized")
            phase_probabilities = result["progress_phase_probabilities"]
            if np.any(phase_probabilities < 0) or np.any(phase_probabilities > 1):
                raise ValueError("Worker phase probabilities must be in [0,1]")
            if not np.allclose(phase_probabilities.sum(axis=-1), 1.0, atol=2e-3, rtol=0):
                raise ValueError("Worker phase probabilities are not normalized")
            return result
        finally:
            input_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)

    def reset(self) -> None:
        if getattr(self, "process", None) is not None and self.process.poll() is None:
            self._command({"command": "reset"})

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        stderr_handle = getattr(self, "stderr_handle", None)
        if stderr_handle is not None and not stderr_handle.closed:
            stderr_handle.close()


class ObjectProgressOnlinePolicy(_policy.BasePolicy):
    """Adds causal ObjectProgress observations before unified pi0.5 inference."""

    def __init__(
        self,
        policy: _policy.BasePolicy,
        *,
        encoder: SiglipHistoryEncoder,
        worker: ObjectProgressWorker,
        task_map: dict[str, int],
        action_input_orientation: str = "training_horizontal_flip",
    ) -> None:
        if not task_map or any(
            not isinstance(key, str) or not isinstance(value, int) for key, value in task_map.items()
        ):
            raise ValueError("task_map must be a non-empty normalized-prompt to integer mapping")
        if action_input_orientation not in ACTION_INPUT_ORIENTATIONS:
            raise ValueError(f"Unsupported action input orientation: {action_input_orientation!r}")
        self.policy = policy
        self.encoder = encoder
        self.worker = worker
        self.task_map = task_map
        self.action_input_orientation = action_input_orientation

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **self.policy.metadata,
            "object_progress_protocol": {
                "version": PROTOCOL_VERSION,
                "history": HISTORY,
                "camera_order": list(CAMERA_ORDER),
                "source_orientation": SOURCE_ORIENTATION,
                "server_orientation": "training_horizontal_flip",
                "action_input_orientation": self.action_input_orientation,
                "previous_action_semantics": "actual_last_executed_7d_action",
            },
        }

    def _protocol(self, value: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if not isinstance(value, dict) or set(value) != PROTOCOL_FIELDS:
            raise ValueError(f"object_progress protocol fields must be exactly {sorted(PROTOCOL_FIELDS)}")
        if value["version"] != PROTOCOL_VERSION:
            raise ValueError(f"Unsupported object_progress protocol version: {value['version']!r}")
        if tuple(value["camera_order"]) != CAMERA_ORDER:
            raise ValueError(f"camera_order must be {list(CAMERA_ORDER)}")
        if value["source_orientation"] != SOURCE_ORIENTATION:
            raise ValueError(f"source_orientation must be {SOURCE_ORIENTATION!r}")
        history = value["history"]
        if not isinstance(history, dict) or set(history) != HISTORY_FIELDS:
            raise ValueError(f"object_progress.history fields must be exactly {sorted(HISTORY_FIELDS)}")
        base = np.asarray(history["base"])
        wrist = np.asarray(history["wrist"])
        state = np.asarray(history["state"])
        valid = np.asarray(history["valid"])
        expected_images = (HISTORY, 256, 256, 3)
        if base.shape != expected_images or base.dtype != np.uint8:
            raise ValueError(f"base history must be {expected_images}/uint8, got {base.shape}/{base.dtype}")
        if wrist.shape != expected_images or wrist.dtype != np.uint8:
            raise ValueError(f"wrist history must be {expected_images}/uint8, got {wrist.shape}/{wrist.dtype}")
        if state.shape != (HISTORY, PROPRIO_DIM) or state.dtype != np.float32 or not np.all(np.isfinite(state)):
            raise ValueError(f"state history must be {(HISTORY, PROPRIO_DIM)}/float32 and finite")
        if valid.shape != (HISTORY,) or valid.dtype != np.bool_ or not np.any(valid):
            raise ValueError(f"history valid mask must be {(HISTORY,)}/bool with at least one true entry")
        previous_action = np.asarray(value["previous_action"])
        if (
            previous_action.shape != (7,)
            or previous_action.dtype != np.float32
            or not np.all(np.isfinite(previous_action))
        ):
            raise ValueError("previous_action must be a finite float32 vector with shape (7,)")
        if type(value["decode_action"]) is not bool:
            raise ValueError("decode_action must be a bool")
        # Horizontal flip is applied exactly once here, for both cameras and the
        # current action-policy image, matching object-progress action training.
        arrays = {
            "base": np.flip(base, axis=2).copy(),
            "wrist": np.flip(wrist, axis=2).copy(),
            "state": state,
            "valid": valid,
            "previous_action": previous_action,
            "previous_action_valid": np.asarray(value["previous_action_valid"]),
        }
        request = {
            "episode_id": value["episode_id"],
            "reset": value["reset"],
            "request_index": value["request_index"],
            "decode_action": value["decode_action"],
        }
        return request, arrays

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        try:
            data = dict(obs)
            request, arrays = self._protocol(data.pop("object_progress", None))
            prompt = _normalize_prompt(str(data["prompt"]))
            if prompt not in self.task_map:
                raise KeyError(f"Prompt is absent from the frozen task map: {prompt}")
            base_history = arrays.pop("base")
            wrist_history = arrays.pop("wrist")
            visual_history, patch_tokens = self.encoder(base_history, wrist_history)
            arrays.update(
                current_base=base_history[-1],
                visual_history=visual_history,
                patch_tokens=patch_tokens,
                task_index=np.asarray(self.task_map[prompt], dtype=np.int64),
            )
            progress = self.worker.step(request, arrays)
            state = {
                "episode_id": request["episode_id"],
                "request_index": request["request_index"],
            }
            if request["decode_action"]:
                current_base = _uint8_image(data["observation/image"], name="observation/image")
                current_wrist = _uint8_image(data["observation/wrist_image"], name="observation/wrist_image")
                if self.action_input_orientation == "training_horizontal_flip":
                    current_base = np.flip(current_base, axis=1).copy()
                    current_wrist = np.flip(current_wrist, axis=1).copy()
                data["observation/image"] = current_base
                data["observation/wrist_image"] = current_wrist
                data.update(progress)
                result = self.policy.infer(data, noise=noise)
                result["object_progress_state"] = state
            else:
                if noise is not None:
                    raise ValueError("Advance-only ObjectProgress requests cannot carry action noise")
                result = {"object_progress_state": state}
            result["object_progress_summary"] = _progress_summary(progress)
            return result
        except Exception:
            self.worker.reset()
            raise

    @override
    def reset(self) -> None:
        self.worker.reset()
        self.policy.reset()
