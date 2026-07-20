"""Run strict full-checkpoint initialization and paired parameter parity for SIF v1."""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import flax.traverse_util as traverse_util
import jax

from openpi.models import sif_manifest
from openpi.training import config as _config
from openpi.training import evidence
from openpi.training import sharding
from openpi.training import train_state

CONFIGS = (
    ("legacy_v1", "sif_v1_pi05_libero_stage1_legacy"),
    ("sif_v1", "sif_v1_pi05_libero_stage1_sif"),
)

# A second materialized 3.4B model costs roughly 6.875 GB even before transient
# workspace. One GiB leaves ample adapter/compiler variance while remaining far
# below that failure mode. This threshold is fixed before the first smoke run.
MAX_SIF_PEAK_INCREMENT_BYTES = 1_073_741_824


def _memory_stats() -> dict[str, int]:
    stats = jax.devices()[0].memory_stats() or {}
    return {key: int(value) for key, value in stats.items() if isinstance(value, int) and not isinstance(value, bool)}


def _initialize(variant: sif_manifest.SifV1Variant, config_name: str) -> dict[str, object]:
    memory_before = _memory_stats()
    config = _config.get_config(config_name)
    _, init_rng = jax.random.split(jax.random.key(config.seed))
    mesh = sharding.make_mesh(config.fsdp_devices)
    state, _ = train_state.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    flat_params = traverse_util.flatten_dict(state.params.to_pure_dict(), sep="/")
    common, specific = sif_manifest.adapter_scope_fingerprints(state.params.to_pure_dict(), variant)
    official = evidence.fingerprint_named_arrays(
        {path: value for path, value in flat_params.items() if not path.startswith("torfa/")},
        scope="sif_v1_official_non_torfa",
    )
    return {
        "variant": variant,
        "config": config_name,
        "step": int(state.step),
        "common": common,
        "specific": specific,
        "official_non_torfa": official,
        "memory_before": memory_before,
        "memory_after": _memory_stats(),
        "compiled_executable_memory_analysis": "unavailable_through_init_train_state_jit_boundary",
    }


def _run_fresh_process(variant: str, output: pathlib.Path) -> dict[str, object]:
    subprocess.run(
        [sys.executable, __file__, "--arm", variant, "--output", str(output)],
        check=True,
        env=os.environ.copy(),
    )
    return json.loads(output.read_text())


def _paired() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="sif-v1-smoke-") as temp_dir:
        temp_path = pathlib.Path(temp_dir)
        results = [_run_fresh_process(variant, temp_path / f"{variant}.json") for variant, _ in CONFIGS]
    if results[0]["common"] != results[1]["common"]:
        raise RuntimeError("Full-model SIF v1 common adapter parity failed")
    if results[0]["official_non_torfa"] != results[1]["official_non_torfa"]:
        raise RuntimeError("Full-model SIF v1 official non-TORFA parity failed")
    peaks = [result["memory_after"].get("peak_bytes_in_use") for result in results]
    if any(peak is None for peak in peaks):
        raise RuntimeError(f"GPU allocator did not report peak_bytes_in_use: {peaks}")
    peak_increment = peaks[1] - peaks[0]
    if peak_increment > MAX_SIF_PEAK_INCREMENT_BYTES:
        raise RuntimeError(
            f"SIF v1 peak allocation increment {peak_increment} exceeds {MAX_SIF_PEAK_INCREMENT_BYTES} bytes"
        )
    return {
        "status": "PASS",
        "max_sif_peak_increment_bytes": MAX_SIF_PEAK_INCREMENT_BYTES,
        "observed_sif_peak_increment_bytes": peak_increment,
        "arms": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("paired", "legacy_v1", "sif_v1"), default="paired")
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    if args.arm == "paired":
        result = _paired()
    else:
        config_name = dict(CONFIGS)[args.arm]
        result = _initialize(args.arm, config_name)
    encoded = json.dumps(result, separators=(",", ":"), sort_keys=True)
    if args.output is None:
        print(encoded)
    else:
        args.output.write_text(encoded)


if __name__ == "__main__":
    main()
