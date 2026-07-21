from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.models import sif as sif_lib
from openpi.models.sif import FIELD_SIDE
from openpi.models.sif import SifPrefix
from openpi.models.sif import assigned_categorical_field_dice
from openpi.models.sif import build_categorical_field_targets
from openpi.models.sif import build_pairwise_field_targets
from openpi.models.sif import field_to_tight_box
from openpi.models.sif import frame_restricted_sif_pair_cost
from openpi.models.sif import mass_normalized_field_pool
from openpi.models.sif import sif_pair_cost
from openpi.models.sif import stable_noisy_or


def _inputs(batch_size=2, embedding_dim=32):
    visual = jax.random.normal(jax.random.key(1), (batch_size, 3, 2 * FIELD_SIDE**2, embedding_dim))
    language = jax.random.normal(jax.random.key(2), (batch_size, 12, embedding_dim))
    language_mask = jnp.ones((batch_size, 12), dtype=jnp.bool_)
    fusion = jax.random.normal(jax.random.key(3), (batch_size, 48, embedding_dim))
    fusion_mask = jnp.ones((batch_size, 48), dtype=jnp.bool_)
    return visual, language, language_mask, fusion, fusion_mask


def _labels(batch_size=2, target_count=4, image_side=32):
    boxes = jnp.zeros((batch_size, 3, 2, target_count, 4), dtype=jnp.float32)
    boxes = boxes.at[..., 0, :].set(jnp.asarray([0.0, 0.0, 0.5, 0.5]))
    boxes = boxes.at[..., 1, :].set(jnp.asarray([0.5, 0.5, 0.5, 0.5]))
    visible = jnp.zeros((batch_size, 3, 2, target_count), dtype=jnp.bool_).at[..., :2].set(True)
    ids = jnp.zeros((batch_size, 3, 2, target_count), dtype=jnp.int32)
    ids = ids.at[..., 0].set(10).at[..., 1].set(20)
    relevance = jnp.zeros_like(visible).at[..., 0].set(True)
    mask_valid = visible
    segmentation = jnp.zeros((batch_size, 3, 2, image_side, image_side), dtype=jnp.int32)
    segmentation = segmentation.at[..., : image_side // 2, : image_side // 2].set(10)
    segmentation = segmentation.at[..., image_side // 2 :, image_side // 2 :].set(20)
    domain = jnp.ones((batch_size, 3, 2), dtype=jnp.bool_)
    return boxes, visible, ids, relevance, mask_valid, segmentation, domain


def test_tanh_gated_sif_residual_starts_as_live_exact_identity():
    module = SifPrefix(
        32,
        num_perception_slots=16,
        num_action_slots=8,
        num_relations=8,
        residual_mode="tanh_gate_v2",
        rngs=nnx.Rngs(0),
    )
    inputs = _inputs(batch_size=1)
    output = module(*inputs)

    assert jnp.any(output.raw_residual != 0.0)
    assert jnp.all(output.residual == 0.0)
    assert output.residual_gate == 0.0
    assert output.raw_residual_rms > 0.0
    assert output.effective_residual_rms == 0.0
    assert output.base_token_rms > 0.0

    def residual_objective(model):
        current = model(*inputs)
        target = jax.lax.stop_gradient(current.raw_residual)
        return jnp.sum(current.residual * target)

    _, zero_gate_gradients = nnx.value_and_grad(residual_objective)(module)
    zero_gate_flat = zero_gate_gradients.flat_state()
    gate_gradient = next(variable.value for path, variable in zero_gate_flat.items() if str(path[0]) == "residual_gate")
    projection_gradients = [
        variable.value for path, variable in zero_gate_flat.items() if str(path[0]) == "residual_proj"
    ]
    assert jnp.abs(gate_gradient) > 0.0
    assert projection_gradients
    assert all(jnp.all(gradient == 0.0) for gradient in projection_gradients)

    module.residual_gate.value = jnp.asarray(0.25, dtype=jnp.float32)
    _, open_gate_gradients = nnx.value_and_grad(residual_objective)(module)
    open_projection_gradients = [
        variable.value for path, variable in open_gate_gradients.flat_state().items() if str(path[0]) == "residual_proj"
    ]
    assert any(jnp.any(gradient != 0.0) for gradient in open_projection_gradients)


def test_log_field_pool_matches_probability_reference():
    assert stable_noisy_or(jnp.asarray([0.25, 0.5]), axis=0) == 0.625

    probabilities = jnp.asarray([[[[0.25, 0.75]]]], dtype=jnp.float32)
    values = jnp.asarray([[[[2.0], [6.0]]]], dtype=jnp.float32)
    np.testing.assert_allclose(
        mass_normalized_field_pool(jnp.log(probabilities), values)[0, 0, 0],
        5.0,
        rtol=1e-6,
        atol=1e-6,
    )


def test_noisy_or_and_tight_box_match_independent_float32_reference():
    rng = np.random.default_rng(7)
    field = rng.uniform(0.001, 0.08, size=(FIELD_SIDE, FIELD_SIDE)).astype(np.float32)

    def reference_noisy_or(values, axis):
        values = values.astype(np.float32)
        return -np.expm1(np.sum(np.log1p(-values), axis=axis, dtype=np.float32))

    def reference_boundaries(axis_presence):
        log_survival = np.log1p(-axis_presence).astype(np.float32)
        first_exclusive = np.concatenate(
            [np.zeros((1,), dtype=np.float32), np.cumsum(log_survival[:-1], dtype=np.float32)]
        )
        last_exclusive = np.concatenate(
            [np.cumsum(log_survival[:0:-1], dtype=np.float32)[::-1], np.zeros((1,), dtype=np.float32)]
        )
        first_mass = axis_presence * np.exp(first_exclusive)
        last_mass = axis_presence * np.exp(last_exclusive)
        positions = np.arange(axis_presence.size, dtype=np.float32)
        first = np.sum(first_mass * positions / axis_presence.size) / np.sum(first_mass)
        last = np.sum(last_mass * (positions + 1.0) / axis_presence.size) / np.sum(last_mass)
        return first, last

    columns = reference_noisy_or(field, axis=0)
    rows = reference_noisy_or(field, axis=1)
    left, right = reference_boundaries(columns)
    top, bottom = reference_boundaries(rows)
    expected_box = np.asarray([left, top, right - left, bottom - top], dtype=np.float32)
    np.testing.assert_allclose(
        stable_noisy_or(field, axis=(0, 1)), reference_noisy_or(field, (0, 1)), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        field_to_tight_box(jnp.log(field), jnp.log1p(-field)),
        expected_box,
        rtol=1e-6,
        atol=1e-6,
    )


def _extreme_log_field_outputs(logits, values):
    log_field = jax.nn.log_softmax(logits, axis=2)
    channel_first_log_field = log_field.reshape(
        logits.shape[0], logits.shape[1], logits.shape[2], FIELD_SIDE, FIELD_SIDE
    )
    object_log_field = channel_first_log_field[:, :, 1:]
    object_log_complement = sif_lib.categorical_object_log_complement(channel_first_log_field)
    boxes = field_to_tight_box(object_log_field, object_log_complement)
    pools = mass_normalized_field_pool(
        object_log_field.reshape(logits.shape[0], logits.shape[1], logits.shape[2] - 1, -1),
        values,
    )
    return log_field, object_log_complement, boxes, pools


def test_underflowed_probability_keeps_box_pool_and_logit_gradients_finite():
    spatial_bias = jnp.linspace(-8.0, 8.0, FIELD_SIDE**2, dtype=jnp.float32)
    logits = jnp.zeros((1, 2, 2, FIELD_SIDE**2), dtype=jnp.float32)
    logits = logits.at[:, :, 1].set(-200.0 + spatial_bias)
    values = jax.random.normal(jax.random.key(31), (1, 2, FIELD_SIDE**2, 3))
    log_field, object_log_complement, boxes, pools = _extreme_log_field_outputs(logits, values)

    assert jnp.all(jnp.exp(log_field[:, :, 1]) == 0.0)
    assert jnp.all(jnp.isfinite(boxes))
    assert jnp.all(jnp.isfinite(pools))
    object_log_field = log_field[:, :, 1:].reshape((1, 2, 1, FIELD_SIDE, FIELD_SIDE))
    matching_cost = sif_pair_cost(
        boxes[:, None],
        object_log_field[:, None],
        object_log_complement[:, None],
        boxes[:, None],
        jnp.ones((1, 1, 2, 1), dtype=jnp.bool_),
        jnp.ones((1, 1, 2, 1, FIELD_SIDE, FIELD_SIDE), dtype=jnp.float32),
        jnp.ones((1, 1, 2, 1, FIELD_SIDE, FIELD_SIDE), dtype=jnp.float32),
        jnp.ones((1, 1), dtype=jnp.bool_),
    )
    assert jnp.all(jnp.isfinite(matching_cost))

    def objective(current_logits):
        _, _, current_boxes, current_pools = _extreme_log_field_outputs(current_logits, values)
        return jnp.sum(current_boxes * jnp.asarray([1.0, 2.0, 3.0, 4.0])) + jnp.sum(current_pools)

    loss, gradient = jax.value_and_grad(objective)(logits)
    assert jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(gradient))
    assert jnp.any(gradient != 0.0)


def test_extreme_logit_box_and_pool_objective_has_32_finite_steps():
    spatial_bias = jnp.sin(jnp.arange(FIELD_SIDE**2, dtype=jnp.float32)) * 12.0
    logits = jnp.zeros((1, 2, 3, FIELD_SIDE**2), dtype=jnp.float32)
    logits = logits.at[:, :, 1].set(-180.0 + spatial_bias)
    logits = logits.at[:, :, 2].set(-220.0 - spatial_bias)
    values = jax.random.normal(jax.random.key(37), (1, 2, FIELD_SIDE**2, 4))
    target_boxes = jnp.asarray([0.2, 0.3, 0.4, 0.5], dtype=jnp.float32)
    target_pools = jnp.asarray([0.5, -0.5, 0.25, -0.25], dtype=jnp.float32)

    def objective(current_logits):
        _, _, boxes, pools = _extreme_log_field_outputs(current_logits, values)
        return jnp.mean(jnp.abs(boxes - target_boxes)) + jnp.mean((pools - target_pools) ** 2)

    for _ in range(32):
        loss, gradient = jax.value_and_grad(objective)(logits)
        assert jnp.isfinite(loss)
        assert jnp.all(jnp.isfinite(gradient))
        assert jnp.any(gradient != 0.0)
        logits = logits - 0.1 * gradient


def test_saturated_categorical_presence_has_finite_multistep_gradients():
    background_logits = jnp.zeros((1, 8), dtype=jnp.float32)
    object_logits = jax.random.normal(jax.random.key(17), (1, 16, 8))
    object_logits = object_logits.at[:, 0, :4].set(100.0)
    object_logits = object_logits.at[:, 1:, :4].set(-100.0)
    categorical = jax.nn.softmax(jnp.concatenate([background_logits[:, None], object_logits], axis=1), axis=1)
    assert jnp.all(categorical[:, 1, :4] == 1.0)
    present = jnp.zeros((1, 2, 16), dtype=jnp.bool_).at[..., 0].set(True)

    def loss_fn(current_logits):
        log_absence = sif_lib.categorical_object_log_absence(
            background_logits,
            current_logits,
            num_views=2,
        )
        return jnp.mean(sif_lib.bernoulli_nll_from_log_absence(log_absence, present))

    for _ in range(32):
        loss, gradient = jax.value_and_grad(loss_fn)(object_logits)
        assert jnp.isfinite(loss)
        assert jnp.all(jnp.isfinite(gradient))
        assert jnp.any(gradient != 0.0)
        object_logits = object_logits - 0.1 * gradient


def test_partial_targets_ignore_orphans_missing_mask_boxes_and_invalid_domains():
    segmentation = jnp.asarray([[[[[10, 99, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]]]])
    boxes = jnp.asarray([[[[[0.0, 0.0, 0.25, 0.25], [0.5, 0.5, 0.5, 0.5]]]]], dtype=jnp.float32)
    visible = jnp.ones((1, 1, 1, 2), dtype=jnp.bool_)
    ids = jnp.asarray([[[[10, 20]]]], dtype=jnp.int32)
    mask_valid = jnp.asarray([[[[True, False]]]])
    domain = jnp.ones((1, 1, 1), dtype=jnp.bool_)
    target, weight = build_pairwise_field_targets(segmentation, boxes, visible, ids, mask_valid, domain, field_side=4)
    assert target[0, 0, 0, 0, 0, 0] == 1.0
    assert weight[0, 0, 0, 0, 0, 1] == 0.0
    assert weight[0, 0, 0, 1, 2, 2] == 0.0
    _, invalid_weight = build_pairwise_field_targets(
        segmentation, boxes, visible, ids, mask_valid, jnp.zeros_like(domain), field_side=4
    )
    assert jnp.all(invalid_weight == 0.0)


def test_categorical_targets_obey_precedence_and_partition_all_17_categories():
    segmentation = jnp.zeros((1, 1, 1, 4, 4), dtype=jnp.int32)
    segmentation = segmentation.at[0, 0, 0, 0, 0].set(10)
    segmentation = segmentation.at[0, 0, 0, 0, 2].set(99)
    boxes = jnp.zeros((1, 1, 1, 16, 4), dtype=jnp.float32)
    boxes = boxes.at[0, 0, 0, 1].set(jnp.asarray([0.0, 0.0, 0.5, 0.5]))
    visible = jnp.zeros((1, 1, 1, 16), dtype=jnp.bool_).at[..., :2].set(True)
    ids = jnp.zeros((1, 1, 1, 16), dtype=jnp.int32).at[..., 0].set(10).at[..., 1].set(20)
    mask_valid = jnp.zeros_like(visible).at[..., 0].set(True)
    domain = jnp.ones((1, 1, 1), dtype=jnp.bool_)
    target, weight = build_categorical_field_targets(
        segmentation,
        boxes,
        visible,
        ids,
        mask_valid,
        domain,
        jnp.arange(16, dtype=jnp.int32)[None],
        jnp.ones((1, 16), dtype=jnp.bool_),
        field_side=4,
    )
    assert target.shape == (1, 1, 1, 17, 4, 4)
    assert target[0, 0, 0, 1, 0, 0] == 1.0
    assert weight[0, 0, 0, 0, 1] == 0.0
    assert weight[0, 0, 0, 0, 2] == 0.0
    assert target[0, 0, 0, 0, 0, 3] == 1.0
    known_partition = jnp.sum(target, axis=3)
    np.testing.assert_array_equal(known_partition > 0.0, weight > 0.0)
    np.testing.assert_allclose(jnp.where(weight > 0.0, known_partition, 1.0), 1.0, rtol=0.0, atol=0.0)

    _, invalid_weight = build_categorical_field_targets(
        segmentation,
        boxes,
        visible,
        ids,
        mask_valid,
        jnp.zeros_like(domain),
        jnp.arange(16, dtype=jnp.int32)[None],
        jnp.ones((1, 16), dtype=jnp.bool_),
        field_side=4,
    )
    assert jnp.all(invalid_weight == 0.0)


def test_assigned_categorical_dice_penalizes_cross_object_contamination():
    segmentation = jnp.asarray([[[[[10, 20], [0, 0]]]]], dtype=jnp.int32)
    boxes = jnp.zeros((1, 1, 1, 2, 4), dtype=jnp.float32)
    visible = jnp.ones((1, 1, 1, 2), dtype=jnp.bool_)
    ids = jnp.asarray([[[[10, 20]]]], dtype=jnp.int32)
    mask_valid = jnp.ones_like(visible)
    domain = jnp.ones((1, 1, 1), dtype=jnp.bool_)
    target_indices = jnp.asarray([[0, 1]], dtype=jnp.int32)
    matched_valid = jnp.ones((1, 2), dtype=jnp.bool_)
    categorical_target, categorical_weight = build_categorical_field_targets(
        segmentation,
        boxes,
        visible,
        ids,
        mask_valid,
        domain,
        target_indices,
        matched_valid,
        field_side=2,
    )
    pair_target, pair_weight = build_pairwise_field_targets(
        segmentation,
        boxes,
        visible,
        ids,
        mask_valid,
        domain,
        field_side=2,
    )
    object_field = jnp.zeros((1, 1, 1, 2, 2, 2), dtype=jnp.float32)
    object_field = object_field.at[0, 0, 0, 0, 0, 0].set(0.6)
    object_field = object_field.at[0, 0, 0, 0, 0, 1].set(0.3)
    object_field = object_field.at[0, 0, 0, 1, 0, 0].set(0.3)
    object_field = object_field.at[0, 0, 0, 1, 0, 1].set(0.6)

    assigned_dice, _ = assigned_categorical_field_dice(
        object_field,
        categorical_target,
        categorical_weight,
    )
    pair_intersection = jnp.sum(object_field * pair_target * pair_weight, axis=(-2, -1))
    pair_predicted_mass = jnp.sum(object_field * pair_weight, axis=(-2, -1))
    pair_target_mass = jnp.sum(pair_target * pair_weight, axis=(-2, -1))
    pair_domain_dice = (2.0 * pair_intersection + 1.0) / (pair_predicted_mass + pair_target_mass + 1.0)

    assert jnp.all(assigned_dice < pair_domain_dice)
    assert pair_weight[0, 0, 0, 0, 0, 1] == 0.0
    assert pair_weight[0, 0, 0, 1, 0, 0] == 0.0
    assert jnp.all(categorical_weight[..., 0, 1] == 1.0)


def test_real_256_to_16_resize_matches_pytorch_continuous_known_weight_reference():
    rng = np.random.default_rng(19)
    known = (rng.random((2, 256, 256)) > 0.35).astype(np.float32)
    numerator = known * rng.random((2, 256, 256), dtype=np.float32)

    def torch_resize(values):
        tensor = torch.from_numpy(values[:, None])
        resized = torch.nn.functional.interpolate(
            tensor,
            size=(FIELD_SIDE, FIELD_SIDE),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return resized[:, 0].numpy()

    jax_weight = np.asarray(sif_lib._resize_field(jnp.asarray(known)))  # noqa: SLF001
    jax_numerator = np.asarray(sif_lib._resize_field(jnp.asarray(numerator)))  # noqa: SLF001
    torch_weight = torch_resize(known)
    torch_numerator = torch_resize(numerator)
    assert np.any((jax_weight > 0.0) & (jax_weight < 1.0))
    np.testing.assert_allclose(jax_weight, torch_weight, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(jax_numerator, torch_numerator, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        jax_numerator / jax_weight,
        torch_numerator / torch_weight,
        rtol=1e-6,
        atol=1e-6,
    )


def test_sif_specific_initializers_are_exact():
    sif = SifPrefix(32, rngs=nnx.Rngs(42))
    assert jnp.array_equal(sif.background_query.value, jnp.zeros((32,), dtype=jnp.float32))
    assert sif.background_bias.value == jnp.log(jnp.asarray(256.0, dtype=jnp.float32))


def test_pair_cost_excludes_giou_for_nonpositive_target_extent():
    target_box = jnp.zeros((1, 1, 1, 1, 4), dtype=jnp.float32)
    cost = sif_pair_cost(
        target_box,
        jnp.full((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), jnp.log(0.5), dtype=jnp.float32),
        jnp.full((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), jnp.log(0.5), dtype=jnp.float32),
        target_box,
        jnp.ones((1, 1, 1, 1), dtype=jnp.bool_),
        jnp.zeros((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), dtype=jnp.float32),
        jnp.zeros((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), dtype=jnp.float32),
        jnp.ones((1, 1), dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(cost, jnp.zeros((1, 1, 1), dtype=jnp.float32))


def test_pair_cost_uses_frozen_availability_weights_and_factor_nine():
    predicted_box = jnp.asarray([[[[[0.0, 0.0, 0.5, 0.5]]]]], dtype=jnp.float32)
    target_box = jnp.asarray([[[[[0.1, 0.0, 0.5, 0.5]]]]], dtype=jnp.float32)
    predicted_field = jnp.full((1, 1, 1, 1, 1, 1), 0.25, dtype=jnp.float32)
    target_field = jnp.ones((1, 1, 1, 1, 1, 1), dtype=jnp.float32)
    nonpadding = jnp.ones((1, 1), dtype=jnp.bool_)

    box_only = sif_pair_cost(
        predicted_box,
        jnp.log(predicted_field),
        jnp.log1p(-predicted_field),
        target_box,
        jnp.ones((1, 1, 1, 1), dtype=jnp.bool_),
        target_field,
        jnp.zeros_like(target_field),
        nonpadding,
    )
    l1 = jnp.asarray(0.1 / 4.0, dtype=jnp.float32)
    giou = sif_lib._pairwise_generalized_iou(predicted_box, target_box)[0, 0, 0, 0, 0]  # noqa: SLF001
    expected_box_only = 9.0 * (5.0 * l1 + 2.0 * (1.0 - giou)) / 7.0
    np.testing.assert_allclose(box_only[0, 0, 0], expected_box_only, rtol=1e-6, atol=1e-6)

    field_only = sif_pair_cost(
        predicted_box,
        jnp.log(predicted_field),
        jnp.log1p(-predicted_field),
        target_box,
        jnp.zeros((1, 1, 1, 1), dtype=jnp.bool_),
        target_field,
        jnp.ones_like(target_field),
        nonpadding,
    )
    bce = -jnp.log(jnp.asarray(0.25, dtype=jnp.float32))
    dice = (2.0 * 0.25 + 1.0) / (0.25 + 1.0 + 1.0)
    expected_field_only = 9.0 * (bce + (1.0 - dice)) / 2.0
    np.testing.assert_allclose(field_only[0, 0, 0], expected_field_only, rtol=1e-6, atol=1e-6)


def test_frame_restricted_cost_matches_independent_per_frame_application():
    rng = np.random.default_rng(23)
    predicted_boxes = jnp.asarray(rng.uniform(0.05, 0.4, size=(1, 3, 2, 2, 4)), dtype=jnp.float32)
    target_boxes = jnp.asarray(rng.uniform(0.05, 0.4, size=(1, 3, 2, 2, 4)), dtype=jnp.float32)
    predicted_fields = jnp.asarray(rng.uniform(0.1, 0.9, size=(1, 3, 2, 2, 2, 2)), dtype=jnp.float32)
    target_fields = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 3, 2, 2, 2, 2)), dtype=jnp.float32)
    target_weight = jnp.asarray(rng.uniform(0.1, 1.0, size=(1, 3, 2, 2, 2, 2)), dtype=jnp.float32)
    box_valid = jnp.ones((1, 3, 2, 2), dtype=jnp.bool_)
    nonpadding = jnp.ones((1, 3, 2), dtype=jnp.bool_)
    restricted = frame_restricted_sif_pair_cost(
        predicted_boxes,
        jnp.log(predicted_fields),
        jnp.log1p(-predicted_fields),
        target_boxes,
        box_valid,
        target_fields,
        target_weight,
        nonpadding,
    )
    independent = jnp.stack(
        [
            sif_pair_cost(
                predicted_boxes[:, frame : frame + 1],
                jnp.log(predicted_fields[:, frame : frame + 1]),
                jnp.log1p(-predicted_fields[:, frame : frame + 1]),
                target_boxes[:, frame : frame + 1],
                box_valid[:, frame : frame + 1],
                target_fields[:, frame : frame + 1],
                target_weight[:, frame : frame + 1],
                nonpadding[:, frame],
            )
            for frame in range(3)
        ],
        axis=1,
    )
    np.testing.assert_allclose(restricted, independent, rtol=1e-6, atol=1e-6)


def test_pair_cost_and_info_nce_make_invalid_domains_nonfinite():
    zero_denominator_cost = sif_pair_cost(
        jnp.zeros((1, 1, 1, 1, 4), dtype=jnp.float32),
        jnp.full((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), jnp.log(0.5), dtype=jnp.float32),
        jnp.full((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), jnp.log(0.5), dtype=jnp.float32),
        jnp.zeros((1, 1, 1, 1, 4), dtype=jnp.float32),
        jnp.zeros((1, 1, 1, 1), dtype=jnp.bool_),
        jnp.zeros((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), dtype=jnp.float32),
        jnp.zeros((1, 1, 1, 1, FIELD_SIDE, FIELD_SIDE), dtype=jnp.float32),
        jnp.ones((1, 1), dtype=jnp.bool_),
    )
    assert not jnp.all(jnp.isfinite(zero_denominator_cost))

    embeddings = jnp.asarray([[[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]]], dtype=jnp.float32)
    object_ids = jnp.asarray([[[1], [1], [2]]], dtype=jnp.int32)
    valid = jnp.ones((1, 3, 1), dtype=jnp.bool_)
    info_nce = sif_lib._identity_info_nce(embeddings, object_ids, valid, 0.1)  # noqa: SLF001
    assert not jnp.isfinite(info_nce)


def test_info_nce_treats_cross_window_same_numeric_id_as_negative():
    embeddings = jnp.ones((2, 3, 1, 2), dtype=jnp.float32) / jnp.sqrt(2.0)
    object_ids = jnp.full((2, 3, 1), 7, dtype=jnp.int32)
    valid = jnp.ones((2, 3, 1), dtype=jnp.bool_)
    loss = sif_lib._identity_info_nce(embeddings, object_ids, valid, 0.1)  # noqa: SLF001
    np.testing.assert_allclose(loss, np.log(2.0), rtol=1e-6, atol=1e-6)


def test_info_nce_uses_exactly_four_directions_with_equal_weight():
    embeddings = jnp.asarray(
        [
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.6, 0.8]],
                [[0.8, 0.6], [0.0, 1.0]],
            ]
        ],
        dtype=jnp.float32,
    )
    object_ids = jnp.asarray([[[1, 2], [1, 2], [1, 2]]], dtype=jnp.int32)
    valid = jnp.ones((1, 3, 2), dtype=jnp.bool_)
    directions = (
        sif_lib._directional_identity_info_nce(embeddings, object_ids, valid, 0.1, 0, 1),  # noqa: SLF001
        sif_lib._directional_identity_info_nce(embeddings, object_ids, valid, 0.1, 1, 0),  # noqa: SLF001
        sif_lib._directional_identity_info_nce(embeddings, object_ids, valid, 0.1, 1, 2),  # noqa: SLF001
        sif_lib._directional_identity_info_nce(embeddings, object_ids, valid, 0.1, 2, 1),  # noqa: SLF001
    )
    assert not jnp.allclose(jnp.stack(directions), directions[0])
    expected = sum(directions) / 4.0
    actual = sif_lib._identity_info_nce(embeddings, object_ids, valid, 0.1)  # noqa: SLF001
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_sif_forward_is_exactly_label_independent():
    module = SifPrefix(32, rngs=nnx.Rngs(11))
    inputs = _inputs(batch_size=1)
    expected = module(*inputs)
    actual = module(*inputs, object_boxes=jnp.full((1, 3, 2, 16, 4), 123.0), arbitrary_label="ignored")
    for expected_leaf, actual_leaf in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(expected_leaf, actual_leaf)


def test_sif_forward_losses_jit_and_gradients_are_finite():
    module = SifPrefix(32, rngs=nnx.Rngs(0))
    inputs = _inputs()
    labels = _labels()

    def loss_fn(model):
        transformed_output = model(*inputs)
        losses, metrics = model.structural_losses_and_metrics(
            transformed_output,
            object_boxes=labels[0],
            object_masks=labels[1],
            object_ids=labels[2],
            object_relevance=labels[3],
            object_mask_valid=labels[4],
            segmentation_history=labels[5],
            structural_domain_valid=labels[6],
            track_temperature=0.1,
        )
        return sum(losses.values()), (losses, metrics)

    output = module(*inputs)
    loss_and_grad = nnx.jit(nnx.value_and_grad(loss_fn, has_aux=True))
    (total, (losses, metrics)), gradients = loss_and_grad(module)
    assert output.field.shape == (2, 3, 2, 16, 16, 17)
    assert output.log_field.shape == output.field.shape
    assert output.presence.shape == (2, 3, 2, 16)
    assert output.log_absence.shape == (2, 3, 2, 16)
    assert output.boxes.shape == (2, 3, 2, 16, 4)
    assert output.identity_embeddings.shape == (2, 3, 16, 256)
    assert output.structured.shape == (2, 16, 32)
    assert output.slot_attention.shape == (2, 3, 2, 16, FIELD_SIDE**2)
    assert jnp.all(output.residual == 0)
    assert jnp.allclose(jnp.sum(output.field, axis=-1), 1.0, rtol=0.0, atol=1e-6)
    assert jnp.all(jnp.isfinite(output.log_field))
    assert jnp.all(jnp.isfinite(output.log_absence))
    assert jnp.allclose(output.presence, -jnp.expm1(output.log_absence), rtol=1e-6, atol=1e-6)
    assert jnp.isfinite(total)
    assert all(jnp.isfinite(value) and value >= 0.0 for value in losses.values())
    assert all(jnp.isfinite(value) for value in metrics.values())
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(gradients))
    specific_gradients = [
        variable.value
        for path, variable in gradients.flat_state().items()
        if str(path[0]) in {"background_query", "background_bias", "identity_proj"}
    ]
    assert specific_gradients
    assert any(jnp.any(gradient != 0.0) for gradient in specific_gradients)

    jitted = nnx.jit(lambda model, values: model(*values))(module, inputs)
    assert jitted.field.shape == output.field.shape
    assert jnp.all(jnp.isfinite(jitted.field))
    assert jnp.allclose(jnp.sum(jitted.field, axis=-1), 1.0, rtol=0.0, atol=1e-6)


def test_box_and_identity_losses_have_independently_finite_gradients():
    inputs = _inputs()
    labels = _labels()

    for component in ("box_l1", "box_giou", "identity_infonce"):
        module = SifPrefix(32, rngs=nnx.Rngs(0))

        def component_loss(model, component=component):
            output = model(*inputs)
            losses, _ = model.structural_losses_and_metrics(
                output,
                object_boxes=labels[0],
                object_masks=labels[1],
                object_ids=labels[2],
                object_relevance=labels[3],
                object_mask_valid=labels[4],
                segmentation_history=labels[5],
                structural_domain_valid=labels[6],
                track_temperature=0.1,
                include_metrics=False,
            )
            return losses[component]

        loss, gradients = nnx.value_and_grad(component_loss)(module)
        assert jnp.isfinite(loss)
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(gradients))


def test_extreme_log_field_structural_components_backpropagate_finitely():
    batch_size, num_frames, num_views, num_objects, num_patches, embedding_dim = 1, 3, 2, 16, 256, 32
    module = SifPrefix(embedding_dim, rngs=nnx.Rngs(91))
    labels = _labels(batch_size=batch_size, target_count=4)
    values = jax.random.normal(jax.random.key(93), (batch_size, num_frames, num_views, num_patches, embedding_dim))
    spatial_bias = jnp.sin(jnp.arange(num_patches, dtype=jnp.float32)) * 10.0
    object_bias = jnp.arange(num_objects, dtype=jnp.float32)[:, None] * 0.25
    logits = jnp.zeros(
        (batch_size, num_frames, num_views, num_objects + 1, num_patches),
        dtype=jnp.float32,
    )
    logits = logits.at[:, :, :, 1:, :].set(-200.0 + object_bias[None, None, None] + spatial_bias)

    def build_output(current_logits):
        log_field_cf = jax.nn.log_softmax(current_logits, axis=3).reshape(
            batch_size, num_frames, num_views, num_objects + 1, FIELD_SIDE, FIELD_SIDE
        )
        object_log_field = log_field_cf[..., 1:, :, :]
        object_log_complement = sif_lib.categorical_object_log_complement(log_field_cf)
        boxes = field_to_tight_box(object_log_field, object_log_complement)
        object_log_field_flat = object_log_field.reshape(batch_size * num_frames, num_views, num_objects, num_patches)
        values_flat = values.reshape(batch_size * num_frames, num_views, num_patches, embedding_dim)
        field_pools = mass_normalized_field_pool(object_log_field_flat, values_flat).reshape(
            batch_size, num_frames, num_objects, embedding_dim
        )
        box_by_object = boxes.transpose(0, 1, 3, 2, 4).reshape(batch_size, num_frames, num_objects, 8)
        deltas = jnp.concatenate(
            [jnp.zeros_like(box_by_object[:, :1]), box_by_object[:, 1:] - box_by_object[:, :-1]],
            axis=1,
        )
        identity_embeddings = module.identity_proj(jnp.concatenate([field_pools, box_by_object, deltas], axis=-1))
        background_logits = current_logits[..., 0, :].reshape(batch_size * num_frames, num_views * num_patches)
        object_logits = (
            current_logits[..., 1:, :]
            .transpose(0, 1, 3, 2, 4)
            .reshape(batch_size * num_frames, num_objects, num_views * num_patches)
        )
        log_absence = sif_lib.categorical_object_log_absence(
            background_logits,
            object_logits,
            num_views=num_views,
        ).reshape(batch_size, num_frames, num_views, num_objects)
        field = jnp.moveaxis(jnp.exp(log_field_cf), -3, -1)
        zero = jnp.zeros((batch_size,), dtype=jnp.float32)
        return sif_lib.SifOutput(
            structured=jnp.zeros((batch_size, 8, embedding_dim), dtype=jnp.float32),
            raw_residual=jnp.zeros((batch_size, 48, embedding_dim), dtype=jnp.float32),
            residual=jnp.zeros((batch_size, 48, embedding_dim), dtype=jnp.float32),
            residual_gate=jnp.asarray(0.0, dtype=jnp.float32),
            raw_residual_rms=zero,
            effective_residual_rms=zero,
            base_token_rms=zero,
            slots=jnp.zeros((batch_size, 8, embedding_dim), dtype=jnp.float32),
            perception_slots=jnp.zeros((batch_size, num_frames, num_objects, embedding_dim), dtype=jnp.float32),
            temporal_slots=jnp.zeros((batch_size, num_frames, 8, embedding_dim), dtype=jnp.float32),
            field=field,
            log_field=jnp.moveaxis(log_field_cf, -3, -1),
            field_pools=field_pools,
            presence=-jnp.expm1(log_absence),
            log_absence=log_absence,
            identity_embeddings=identity_embeddings,
            relation_attention=jnp.zeros((batch_size, 8, 8), dtype=jnp.float32),
            boxes=boxes,
            relevance_logits=jnp.zeros((batch_size, num_frames, num_views, num_objects), dtype=jnp.float32),
            active_indices=jnp.zeros((batch_size, 8), dtype=jnp.int32),
        )

    output = build_output(logits)
    pair_targets, pair_weights = build_pairwise_field_targets(
        labels[5], labels[0], labels[1], labels[2], labels[4], labels[6]
    )
    object_log_field = output.log_field[..., 1:].transpose(0, 1, 2, 5, 3, 4)
    object_log_complement = sif_lib.categorical_object_log_complement(jnp.moveaxis(output.log_field, -1, -3))
    matching_cost = sif_pair_cost(
        output.boxes,
        object_log_field,
        object_log_complement,
        labels[0],
        labels[1],
        pair_targets,
        pair_weights,
        jnp.any(labels[1], axis=(1, 2)),
    )
    losses, _ = module.structural_losses_and_metrics(
        output,
        object_boxes=labels[0],
        object_masks=labels[1],
        object_ids=labels[2],
        object_relevance=labels[3],
        object_mask_valid=labels[4],
        segmentation_history=labels[5],
        structural_domain_valid=labels[6],
        track_temperature=0.1,
        include_metrics=False,
    )
    assert jnp.all(jnp.isfinite(matching_cost))
    assert jnp.all(jnp.isfinite(output.log_field))
    assert jnp.isfinite(losses["field_ce"])

    for component in ("box_l1", "box_giou", "identity_infonce"):

        def objective(current_logits, component=component):
            current_output = build_output(current_logits)
            current_losses, _ = module.structural_losses_and_metrics(
                current_output,
                object_boxes=labels[0],
                object_masks=labels[1],
                object_ids=labels[2],
                object_relevance=labels[3],
                object_mask_valid=labels[4],
                segmentation_history=labels[5],
                structural_domain_valid=labels[6],
                track_temperature=0.1,
                include_metrics=False,
            )
            return current_losses[component]

        loss, gradient = jax.value_and_grad(objective)(logits)
        assert jnp.isfinite(loss)
        assert jnp.all(jnp.isfinite(gradient))
        assert jnp.any(gradient != 0.0)
