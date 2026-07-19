import jax
import jax.numpy as jnp

from openpi.models.hungarian import hungarian_single
from openpi.models.hungarian import match_padded


def test_hungarian_known_optimum_and_jit():
    cost = jnp.asarray(
        [
            [9.0, 2.0, 7.0, 8.0],
            [6.0, 4.0, 3.0, 7.0],
            [5.0, 8.0, 1.0, 8.0],
        ]
    )
    rows, columns = jax.jit(hungarian_single)(cost)
    assert float(jnp.sum(cost[rows, columns])) == 9.0
    assert len(set(map(int, rows))) == 3
    assert len(set(map(int, columns))) == 3


def test_hungarian_padding_never_supervises_invalid_target():
    cost = jnp.asarray([[1.0, 100.0, 0.0], [100.0, 1.0, 0.0]])
    rows, columns, valid = jax.jit(match_padded)(cost, jnp.asarray([True, True, False]))
    matched = {(int(row), int(column)) for row, column, keep in zip(rows, columns, valid, strict=True) if keep}
    assert matched == {(0, 0), (1, 1)}
