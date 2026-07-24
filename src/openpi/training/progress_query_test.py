import pytest
import torch

from openpi.training.progress_query import ObjectProgressQuery
from openpi.training.progress_query import ProgressQueryConfig
from openpi.training.progress_query import progress_query_loss


def _inputs(queries=4):
    generator = torch.Generator().manual_seed(17)
    return {
        "visual_history": torch.randn((queries, 8, 2, 32), generator=generator),
        "history_valid": torch.ones((queries, 8), dtype=torch.bool),
        "tracked_slots": torch.randn((queries, 4, 32), generator=generator),
        "geometry": torch.randn((queries, 4, 8), generator=generator),
        "slot_mask": torch.ones((queries, 4), dtype=torch.bool),
        "proprio_history": torch.randn((queries, 8, 8), generator=generator),
        "previous_action": torch.randn((queries, 7), generator=generator),
        "previous_action_valid": torch.ones(queries, dtype=torch.bool),
        "language": torch.randn((queries, 32), generator=generator),
        "initial_belief": torch.zeros((1, 16)),
    }


def _model():
    torch.manual_seed(3)
    return ObjectProgressQuery(ProgressQueryConfig(feature_dim=32, belief_dim=16, max_slots=4, dropout=0.0)).eval()


def test_progress_query_shapes_and_explicit_reset():
    model = _model()
    inputs = _inputs()
    first = model.forward_episode(**inputs)
    second = model.forward_episode(**inputs)
    assert first.belief.shape == (4, 16)
    assert first.phase_probabilities.shape == (4, 4)
    torch.testing.assert_close(first.phase_probabilities, torch.softmax(first.phase_logits, dim=-1), rtol=0, atol=1e-6)
    torch.testing.assert_close(first.phase_probabilities.sum(dim=-1), torch.ones(4), rtol=0, atol=1e-6)
    assert first.phase_logits.shape == (4, 4)
    assert first.primitive_logits.shape == (4, 17)
    assert first.skill_logits.shape == (4, 2)
    assert first.role_address_logits.shape == (4, 3, 5)
    assert first.role_probabilities.shape == (4, 3, 5)
    assert first.role_slot_probabilities.shape == (4, 3, 4)
    torch.testing.assert_close(first.role_probabilities.sum(-1), torch.ones((4, 3)))
    torch.testing.assert_close(first.belief, second.belief, rtol=0, atol=0)
    carried = model.forward_episode(**(inputs | {"initial_belief": first.final_belief}))
    assert not torch.equal(first.belief, carried.belief)


def test_step_matches_episode_unroll_and_explicit_reset():
    model = _model()
    inputs = _inputs()
    episode = model.forward_episode(**inputs)
    hidden = inputs["initial_belief"]
    beliefs = []
    for index in range(4):
        step_inputs = {name: value[index : index + 1] for name, value in inputs.items() if name != "initial_belief"}
        step = model.step(**step_inputs, previous_belief=hidden)
        beliefs.append(step.belief)
        hidden = step.final_belief
    torch.testing.assert_close(torch.cat(beliefs), episode.belief, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(hidden, episode.final_belief, rtol=1e-5, atol=1e-6)

    second_inputs = {name: value[1:2] for name, value in inputs.items() if name != "initial_belief"}
    reset = model.step(**second_inputs, previous_belief=model.initial_belief(device="cpu"))
    carried = model.step(**second_inputs, previous_belief=episode.belief[:1])
    assert not torch.equal(reset.belief, carried.belief)


def test_role_probabilities_mask_padding_but_preserve_null_mass():
    model = _model()
    inputs = _inputs()
    inputs["slot_mask"][:, 2:] = False
    output = model.forward_episode(**inputs)
    assert torch.all(output.role_slot_probabilities[..., 2:] == 0)
    torch.testing.assert_close(output.role_probabilities.sum(-1), torch.ones((4, 3)))
    assert torch.all(output.role_probabilities[..., -1] > 0)


def test_role_address_logits_follow_slot_permutation():
    model = _model()
    inputs = _inputs()
    original = model.forward_episode(**inputs)
    permutation = torch.tensor([2, 0, 3, 1])
    permuted = model.forward_episode(
        **(
            inputs
            | {
                "tracked_slots": inputs["tracked_slots"][:, permutation],
                "geometry": inputs["geometry"][:, permutation],
                "slot_mask": inputs["slot_mask"][:, permutation],
            }
        )
    )
    torch.testing.assert_close(original.belief, permuted.belief, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        original.role_address_logits[:, :, permutation], permuted.role_address_logits[:, :, :4], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        original.role_address_logits[:, :, 4], permuted.role_address_logits[:, :, 4], rtol=1e-5, atol=1e-6
    )


def test_progress_query_loss_is_finite_and_trains_all_heads():
    model = _model().train()
    output = model.forward_episode(**_inputs())
    target = {
        "phase": torch.tensor([0, 1, 2, 3]),
        "primitive": torch.tensor([0, 1, 6, 16]),
        "skill": torch.tensor([0, 0, 1, 1]),
        "transition": torch.tensor([False, True, False, True]),
        "completion": torch.tensor([False, False, False, True]),
        "role_address": torch.tensor([[0, 4, 4], [0, 4, 4], [1, 2, 4], [1, 2, 4]]),
        "role_valid": torch.tensor(
            [[True, False, False], [True, False, False], [True, True, False], [True, True, False]]
        ),
        "uncertainty": torch.tensor([False, False, True, False]),
    }
    losses = progress_query_loss(output, target)
    assert set(losses) == {"total", "phase", "primitive", "skill", "transition", "completion", "address"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    for head in (
        model.phase_head,
        model.primitive_head,
        model.skill_head,
        model.transition_head,
        model.completion_head,
        model.null_address_head,
    ):
        assert head.weight.grad is not None


def test_progress_query_rejects_implicit_empty_history():
    model = _model()
    inputs = _inputs()
    inputs["history_valid"][0] = False
    with pytest.raises(ValueError, match="causal history"):
        model.forward_episode(**inputs)


def test_progress_query_uses_history_order_and_action_validity():
    model = _model()
    inputs = _inputs()
    original = model.forward_episode(**inputs)
    reversed_history = model.forward_episode(
        **(
            inputs
            | {
                "visual_history": inputs["visual_history"].flip(1),
                "proprio_history": inputs["proprio_history"].flip(1),
            }
        )
    )
    assert not torch.equal(original.belief, reversed_history.belief)
    invalid_action = model.forward_episode(**(inputs | {"previous_action_valid": torch.zeros(4, dtype=torch.bool)}))
    assert not torch.equal(original.belief, invalid_action.belief)
