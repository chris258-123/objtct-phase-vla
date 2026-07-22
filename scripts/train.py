import dataclasses
import functools
import logging
import pathlib
import platform
import subprocess

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.evidence as _evidence
from openpi.training.libero_plus import LiberoPlusSplitManifest
import openpi.training.sharding as sharding
import openpi.training.train_state as _train_state
import openpi.training.utils as training_utils

init_train_state = _train_state.init_train_state
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _evidence_record(record: str, **fields: object) -> dict[str, object]:
    return {
        "schema": _evidence.TRAINING_EVIDENCE_SCHEMA,
        "version": 2,
        "record": record,
        **fields,
    }


def _run_evidence_record(
    config: _config.TrainConfig,
    evidence_path: pathlib.Path,
    dirty_files: list[str],
    dirty_file_sha256: dict[str, str],
) -> dict[str, object]:
    if not isinstance(config.data, _config.LiberoPlusDataConfig):
        raise TypeError("Training evidence requires LiberoPlusDataConfig")
    manifest = LiberoPlusSplitManifest.load(config.data.split_manifest_path)
    resolved_config, resolved_config_sha256 = _evidence.resolved_train_config(
        dataclasses.replace(config, evidence_path=str(evidence_path))
    )
    return _evidence_record(
        "run",
        config=config.name,
        exp_name=config.exp_name,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip(),
        seed=config.seed,
        batch_size=config.batch_size,
        log_interval=config.log_interval,
        num_train_steps=config.num_train_steps,
        start_step=0,
        manifest_fingerprint=manifest.manifest_fingerprint,
        evaluation_fingerprint=manifest.evaluation_fingerprint,
        index_sha256=manifest.index_sha256,
        evidence_path=str(evidence_path),
        resolved_config=resolved_config,
        resolved_config_sha256=resolved_config_sha256,
        dirty_files=dirty_files,
        dirty_file_sha256=dirty_file_sha256,
        norm_stats_sha256=_evidence.config_norm_stats_sha256(config),
    )


def _params_evidence_record(
    config: _config.TrainConfig,
    train_state: training_utils.TrainState,
    state_step: int,
    milestones: list[str],
    *,
    include_full: bool,
) -> dict[str, object]:
    record = _evidence_record(
        "params",
        state_step=state_step,
        milestones=milestones,
        trainable_params=_evidence.fingerprint_trainable_params(train_state.params, config.trainable_filter),
    )
    if include_full:
        record["frozen_params"] = _evidence.fingerprint_frozen_params(train_state.params, config.freeze_filter)
        record["full_params"] = _evidence.fingerprint_full_params(train_state.params)
    return record


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        diagnostics = {}
        compute_with_diagnostics = getattr(model, "compute_loss_with_diagnostics", None)
        if compute_with_diagnostics is None:
            chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        elif phase_moe_aux_scale is not None:
            chunked_loss, diagnostics = compute_with_diagnostics(
                rng,
                observation,
                actions,
                train=True,
                phase_moe_aux_scale=phase_moe_aux_scale,
            )
        else:
            chunked_loss, diagnostics = compute_with_diagnostics(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss), diagnostics

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    phase_moe_aux_scale = None
    if getattr(config.model, "phase_moe", False):
        if observation.por_phase_probabilities is None:
            raise ValueError("Phase-MoE training requires Phase probabilities")
        warmup_steps = max(int(config.num_train_steps * 0.2), 1)
        anneal_start = warmup_steps + int(0.7 * (config.num_train_steps - warmup_steps))
        is_warmup = state.step < warmup_steps
        uniform_phase = jnp.full_like(observation.por_phase_probabilities, 0.25)
        observation = observation.replace(
            por_phase_probabilities=jnp.where(
                is_warmup,
                uniform_phase,
                observation.por_phase_probabilities,
            )
        )
        anneal_progress = jnp.clip(
            (state.step - anneal_start) / max(config.num_train_steps - anneal_start, 1),
            0.0,
            1.0,
        )
        phase_moe_aux_scale = jnp.where(
            is_warmup,
            0.0,
            1.0 - 0.9 * anneal_progress,
        )
    elif getattr(config.model, "phase_guarded", False):
        if observation.por_phase_probabilities is None:
            raise ValueError("Phase-guarded training requires predicted Phase probabilities")
        dropout_rng = jax.random.fold_in(train_rng, 0x50484153)
        use_uniform = jax.random.bernoulli(
            dropout_rng,
            p=config.model.phase_guarded_uniform_dropout,
            shape=(observation.por_phase_probabilities.shape[0], 1),
        )
        uniform_phase = jnp.full_like(observation.por_phase_probabilities, 0.25)
        observation = observation.replace(
            por_phase_probabilities=jnp.where(
                use_uniform,
                uniform_phase,
                observation.por_phase_probabilities,
            )
        )
    elif getattr(config.model, "phase_token", False):
        if observation.por_phase_probabilities is None:
            raise ValueError("Phase-token training requires Phase probabilities")
        dropout_rng = jax.random.fold_in(train_rng, 0x5048544B)
        use_uniform = jax.random.bernoulli(
            dropout_rng,
            p=config.model.phase_token_uniform_dropout,
            shape=(observation.por_phase_probabilities.shape[0], 1),
        )
        uniform_phase = jnp.full_like(observation.por_phase_probabilities, 0.25)
        observation = observation.replace(
            por_phase_probabilities=jnp.where(
                use_uniform,
                uniform_phase,
                observation.por_phase_probabilities,
            )
        )

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, diagnostics), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
        **diagnostics,
    }
    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    provenance = _evidence.require_provenance_worktree(_REPO_ROOT) if config.evidence_path is not None else None

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    start_step = int(train_state.step)
    evidence_writer = None
    evidence_metric_count = 0
    evidence_param_steps: list[int] = []
    final_trainable_params = None
    final_frozen_params = None
    final_full_params = None
    if config.evidence_path is not None:
        if resuming or start_step != 0:
            raise ValueError("Training evidence requires a fresh run from state step 0")
        evidence_writer = _evidence.JsonlEvidenceWriter(config.evidence_path)
        assert provenance is not None
        dirty_files, dirty_file_sha256 = provenance
        evidence_writer.write(_run_evidence_record(config, evidence_writer.path, dirty_files, dirty_file_sha256))
        state0_record = _params_evidence_record(config, train_state, 0, ["state0"], include_full=True)
        evidence_writer.write(state0_record)
        evidence_param_steps.append(0)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    try:
        for step in pbar:
            with sharding.set_mesh(mesh):
                train_state, info = ptrain_step(train_rng, train_state, batch)
            infos.append(info)

            if evidence_writer is not None:
                state_step = int(train_state.step)
                raw_metrics = _evidence.finite_scalar_metrics(info)
                evidence_writer.write(
                    _evidence_record("metrics", step=state_step - 1, state_step=state_step, metrics=raw_metrics)
                )
                evidence_metric_count += 1

                milestones = []
                if state_step == 100:
                    milestones.append("state100")
                if state_step == config.num_train_steps:
                    milestones.append("final")
                if milestones:
                    params_record = _params_evidence_record(
                        config, train_state, state_step, milestones, include_full="final" in milestones
                    )
                    evidence_writer.write(params_record)
                    evidence_param_steps.append(state_step)
                    if "final" in milestones:
                        final_trainable_params = params_record["trainable_params"]
                        final_frozen_params = params_record["frozen_params"]
                        final_full_params = params_record["full_params"]

            if step % config.log_interval == 0:
                stacked_infos = common_utils.stack_forest(infos)
                reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
                info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
                pbar.write(f"Step {step}: {info_str}")
                wandb.log(reduced_info, step=step)
                infos = []
            batch = next(data_iter)

            if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
                _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

        logging.info("Waiting for checkpoint manager to finish")
        checkpoint_manager.wait_until_finished()
        if evidence_writer is not None:
            evidence_writer.write(
                _evidence_record(
                    "complete",
                    state_step=int(train_state.step),
                    metric_count=evidence_metric_count,
                    params_state_steps=evidence_param_steps,
                    final_trainable_params=final_trainable_params,
                    final_frozen_params=final_frozen_params,
                    final_full_params=final_full_params,
                )
            )
    finally:
        if evidence_writer is not None:
            evidence_writer.close()


if __name__ == "__main__":
    main(_config.cli())
