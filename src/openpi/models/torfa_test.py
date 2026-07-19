from flax import nnx
import jax
import jax.numpy as jnp

from openpi.models.torfa import TorfaPrefix
from openpi.models.torfa import _adjacent_tracking_metric_totals
from openpi.models.torfa import _aggregate_pair_geometry
from openpi.models.torfa import _joint_active_scores
from openpi.models.torfa import rms_normalize


def _inputs():
    visual = jax.random.normal(jax.random.key(1), (2, 3, 32, 32))
    language = jax.random.normal(jax.random.key(2), (2, 12, 32))
    language_mask = jnp.ones((2, 12), dtype=jnp.bool_)
    fusion = jax.random.normal(jax.random.key(3), (2, 48, 32))
    fusion_mask = jnp.concatenate([jnp.ones((2, 32), dtype=jnp.bool_), jnp.zeros((2, 16), dtype=jnp.bool_)], axis=1)
    return visual, language, language_mask, fusion, fusion_mask


def _labels():
    boxes = jnp.zeros((2, 3, 2, 32, 4), dtype=jnp.float32)
    boxes = boxes.at[..., 0, :].set(jnp.asarray([0.1, 0.1, 0.3, 0.3]))
    boxes = boxes.at[..., 1, :].set(jnp.asarray([0.55, 0.55, 0.25, 0.25]))
    valid = jnp.zeros((2, 3, 2, 32), dtype=jnp.bool_).at[..., :2].set(True)
    object_ids = jnp.zeros((2, 3, 2, 32), dtype=jnp.int32)
    object_ids = object_ids.at[..., 0].set(10).at[..., 1].set(20)
    relevance = jnp.zeros((2, 3, 2, 32), dtype=jnp.bool_).at[..., 0].set(True)
    segmentation = jnp.zeros((2, 3, 2, 32, 32), dtype=jnp.int32)
    segmentation = segmentation.at[..., :16, :16].set(10)
    segmentation = segmentation.at[..., 16:, 16:].set(20)
    mask_valid = jnp.zeros((2, 3, 2, 32), dtype=jnp.bool_).at[..., :2].set(True)
    return boxes, valid, object_ids, relevance, mask_valid, segmentation


def test_torfa_k32_to_k8_relations_dense_fusion_and_label_independence():
    module = TorfaPrefix(
        32,
        num_perception_slots=32,
        num_action_slots=8,
        num_relations=8,
        rngs=nnx.Rngs(0),
    )
    visual, language, language_mask, fusion, fusion_mask = _inputs()
    output = module(visual, language, language_mask, fusion, fusion_mask)
    assert output.structured.shape == (2, 16, 32)
    assert output.perception_slots.shape == (2, 3, 32, 32)
    assert output.temporal_slots.shape == (2, 3, 8, 32)
    assert output.slot_attention.shape == (2, 3, 2, 32, 16)
    assert output.relation_attention.shape == (2, 8, 56)
    assert output.boxes.shape == (2, 3, 2, 32, 4)
    assert output.objectness_logits.shape == (2, 3, 2, 32)
    assert output.relevance_logits.shape == (2, 3, 2, 32)
    assert jnp.all(output.residual == 0)
    assert jnp.allclose(jnp.sqrt(jnp.mean(output.structured.astype(jnp.float32) ** 2, axis=-1)), 1.0, atol=1e-3)
    assert jnp.allclose(jnp.sqrt(jnp.mean(rms_normalize(visual) ** 2, axis=-1)), 1.0, atol=1e-3)

    labels = _labels()
    with_labels = module(visual, language, language_mask, fusion, fusion_mask, object_boxes=labels[0])
    assert jnp.array_equal(output.structured, with_labels.structured)

    module.residual_proj.kernel.value = jnp.eye(32, dtype=jnp.float32)
    fused = module(visual, language, language_mask, fusion, fusion_mask)
    assert jnp.any(jnp.abs(fused.residual[:, 16:32]) > 0)
    assert jnp.all(fused.residual[:, 32:] == 0)


def test_structural_losses_are_finite_and_differentiable():
    module = TorfaPrefix(32, num_perception_slots=16, num_action_slots=8, num_relations=8, rngs=nnx.Rngs(0))
    visual, language, language_mask, fusion, fusion_mask = _inputs()
    boxes, valid, object_ids, relevance, mask_valid, segmentation = _labels()

    def loss_fn(model):
        output = model(visual, language, language_mask, fusion, fusion_mask)
        losses, metrics = model.structural_losses_and_metrics(
            output,
            object_boxes=boxes,
            object_masks=valid,
            object_ids=object_ids,
            object_relevance=relevance,
            object_mask_valid=mask_valid,
            segmentation_history=segmentation,
            track_temperature=0.1,
        )
        return sum(losses.values()), (losses, metrics)

    (total, (losses, metrics)), gradients = nnx.value_and_grad(loss_fn, has_aux=True)(module)
    assert jnp.isfinite(total)
    assert all(jnp.isfinite(value) and value > 0 for value in losses.values())
    assert all(jnp.isfinite(value) for value in metrics.values())
    assert 0.0 <= metrics["objectness_f1"] <= 1.0
    assert 0.0 <= metrics["top8_relevance_recall"] <= 1.0
    assert 0.0 <= metrics["temporal_retrieval"] <= 1.0
    assert 0.0 <= metrics["id_switch_rate"] <= 1.0
    assert metrics["box_count"] > 0
    assert metrics["mask_count"] > 0
    gradient_leaves = jax.tree.leaves(gradients)
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in gradient_leaves)
    assert sum(float(jnp.sum(jnp.abs(leaf))) for leaf in gradient_leaves) > 0


def test_joint_evidence_keeps_historically_visible_slot_active():
    objectness = jnp.full((1, 3, 2, 9), -20.0)
    relevance = jnp.full((1, 3, 2, 9), -20.0)
    objectness = objectness.at[:, :2, :, 0].set(12.0)
    relevance = relevance.at[:, :2, :, 0].set(12.0)
    objectness = objectness.at[..., 1:8].set(12.0)
    relevance = relevance.at[..., 1:8].set(12.0)
    objectness = objectness.at[..., 8].set(-2.0)
    relevance = relevance.at[..., 8].set(-2.0)

    scores = jax.jit(_joint_active_scores)(objectness, relevance)
    _, active_indices = jax.lax.top_k(scores, 8)
    assert 0 in set(map(int, active_indices[0]))
    assert scores[0, 0] > scores[0, 8]


def test_invisible_view_boxes_do_not_change_aggregated_geometry():
    boxes = jnp.zeros((1, 3, 2, 2, 4), dtype=jnp.float32)
    boxes = boxes.at[..., 0, :].set(jnp.asarray([0.1, 0.1, 0.2, 0.2]))
    boxes = boxes.at[..., 1, :].set(jnp.asarray([0.6, 0.6, 0.2, 0.2]))
    objectness = jnp.full((1, 3, 2, 2), 20.0)
    objectness = objectness.at[:, :, 1].set(-1e6)
    active_indices = jnp.asarray([[0, 1]], dtype=jnp.int32)
    pair_indices = jnp.asarray([[0, 1], [1, 0]], dtype=jnp.int32)

    aggregate = jax.jit(_aggregate_pair_geometry)(boxes, objectness, active_indices, pair_indices)
    perturbed = boxes.at[:, :, 1, 0].set(jnp.asarray([0.8, 0.05, 0.1, 0.7]))
    perturbed = perturbed.at[:, :, 1, 1].set(jnp.asarray([0.05, 0.8, 0.7, 0.1]))
    perturbed_aggregate = jax.jit(_aggregate_pair_geometry)(perturbed, objectness, active_indices, pair_indices)
    assert jnp.array_equal(aggregate, perturbed_aggregate)


def test_temporal_metrics_detect_framewise_slot_switches():
    embeddings = jnp.asarray([[[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]])
    frame_ids = jnp.asarray([[[10, 20], [20, 10]]], dtype=jnp.int32)
    frame_valid = jnp.ones((1, 2, 2), dtype=jnp.bool_)
    target_slots = jnp.asarray([[[0, 1], [1, 0]]], dtype=jnp.int32)
    target_matched = jnp.ones((1, 2, 2), dtype=jnp.bool_)
    target_ids = jnp.asarray([[[10, 20], [10, 20]]], dtype=jnp.int32)
    target_visible = jnp.ones((1, 2, 2), dtype=jnp.bool_)

    totals = jax.jit(_adjacent_tracking_metric_totals)(
        embeddings,
        frame_ids,
        frame_valid,
        target_slots,
        target_matched,
        target_ids,
        target_visible,
    )

    assert totals["temporal_retrieval_correct"] == 4
    assert totals["temporal_retrieval_count"] == 4
    assert totals["temporal_retrieval_chance_sum"] == 2
    assert totals["id_switches"] == 2
    assert totals["id_switch_count"] == 2
