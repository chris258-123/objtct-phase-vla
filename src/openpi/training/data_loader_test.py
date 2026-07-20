import dataclasses

import jax
import numpy as np

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


class _SampleIdDataset:
    def __init__(self, model_config, num_samples):
        self._dataset = _data_loader.FakeDataset(model_config, num_samples)

    def __getitem__(self, index):
        item = self._dataset[index]
        item["state"] = np.full_like(item["state"], index)
        item["sample_id"] = f"sample-{index}"
        return item

    def __len__(self):
        return len(self._dataset)


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for metadata, batch in batches:
        assert metadata == _data_loader.HostBatchMetadata(())
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for metadata, batch in batches:
        assert metadata == _data_loader.HostBatchMetadata(())
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_metadata_stays_on_host_and_matches_prefetched_numeric_batch():
    model_config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _SampleIdDataset(model_config, 8)
    raw_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=2,
        num_batches=4,
        num_workers=2,
    )
    loader = _data_loader.DataLoaderImpl(_config.DataConfig(repo_id="fake"), raw_loader)

    batches = list(loader.iter_with_metadata())
    assert len(batches) == 4
    for observation, _, metadata in batches:
        indices = tuple(int(value) for value in np.asarray(observation.state[:, 0]))
        assert metadata.sample_ids == tuple(f"sample-{index}" for index in indices)
        assert all(isinstance(sample_id, str) for sample_id in metadata.sample_ids)


def test_independent_seed42_shuffled_worker_loaders_consume_identical_order():
    model_config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)

    def consume():
        raw_loader = _data_loader.TorchDataLoader(
            _SampleIdDataset(model_config, 16),
            local_batch_size=2,
            shuffle=True,
            num_batches=8,
            num_workers=2,
            seed=42,
        )
        loader = _data_loader.DataLoaderImpl(_config.DataConfig(repo_id="fake"), raw_loader)
        consumed = []
        for observation, _, metadata in loader.iter_with_metadata():
            numeric_indices = tuple(int(value) for value in np.asarray(observation.state[:, 0]))
            consumed.extend(zip(metadata.sample_ids, numeric_indices, strict=True))
        return tuple(consumed)

    first = consume()
    second = consume()
    assert first == second
    assert tuple(index for _, index in first) != tuple(range(16))
    assert all(sample_id == f"sample-{index}" for sample_id, index in first)


def test_with_fake_dataset():
    config = _config.get_config("debug")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)
