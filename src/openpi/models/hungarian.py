# Copyright 2026 The Scenic Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JIT-compatible exact Hungarian matching.

Adapted from Google Scenic's ``hungarian_jax.py``. This version adds the
padding-mask contract used by TORFA's fixed-size object targets.
"""

import jax
import jax.numpy as jnp


def hungarian_single(cost: jax.Array) -> jax.Array:
    """Return optimal ``[row_indices, column_indices]`` for one cost matrix."""
    is_transpose = cost.shape[0] > cost.shape[1]
    if is_transpose:
        cost = cost.T

    num_rows, num_columns = cost.shape
    one_hot_columns = jnp.eye(num_columns + 1)

    def row_scan(state, row):
        row_potential, column_potential, parent = state
        parent = jax.lax.dynamic_update_index_in_dim(parent, row, 0, axis=0)

        def search_body(search_state):
            row_potential, column_potential, used, minimum, path, column = search_state
            used = jnp.logical_or(used, one_hot_columns[column])
            used_columns = used[1:]
            paired_row = parent[column]
            reduced_cost = cost[paired_row - 1] - row_potential[paired_row] - column_potential[1:]
            reduced_cost = jnp.where(used_columns, jnp.full_like(reduced_cost, 1e10), reduced_cost)
            improves = reduced_cost < minimum
            path = jnp.where(improves, jnp.full_like(path, column), path)
            minimum = jnp.where(improves, reduced_cost, minimum)
            masked_minimum = jnp.where(used_columns, jnp.full_like(minimum, 1e10), minimum)
            next_column = jnp.argmin(masked_minimum) + 1
            delta = jnp.min(minimum, initial=1e10, where=jnp.logical_not(used_columns))
            row_indices = jnp.where(used, parent, num_rows + 1)
            row_potential = row_potential.at[row_indices].add(delta)
            column_potential = jnp.where(used, column_potential - delta, column_potential)
            minimum = jnp.where(jnp.logical_not(used_columns), minimum - delta, minimum)
            return row_potential, column_potential, used, minimum, path, next_column

        def search_condition(search_state):
            return parent[search_state[-1]] != 0

        search_state = (
            row_potential,
            column_potential,
            jnp.zeros((num_columns + 1,), dtype=jnp.bool_),
            jnp.full((num_columns,), 1e10, dtype=jnp.float32),
            jnp.zeros((num_columns,), dtype=jnp.int32),
            0,
        )
        row_potential, column_potential, _, _, path, column = jax.lax.while_loop(
            search_condition, search_body, search_state
        )

        def backtrack_body(backtrack_state):
            parent, column = backtrack_state
            previous_column = path[column - 1]
            parent = jax.lax.dynamic_update_index_in_dim(parent, parent[previous_column], column, axis=0)
            return parent, previous_column

        parent, _ = jax.lax.while_loop(
            lambda backtrack_state: backtrack_state[1] != 0,
            backtrack_body,
            (parent, column),
        )
        return (row_potential, column_potential, parent), None

    initial_state = (
        jnp.zeros((num_rows + 2,), dtype=jnp.float32),
        jnp.zeros((num_columns + 1,), dtype=jnp.float32),
        jnp.zeros((num_columns + 1,), dtype=jnp.int32),
    )
    (_, _, parent), _ = jax.lax.scan(row_scan, initial_state, jnp.arange(1, num_rows + 1))

    if num_rows != num_columns:
        parent, column_indices = jax.lax.top_k(parent[1:], num_rows)
    else:
        parent, column_indices = parent[1:], jnp.arange(num_rows)
    row_indices = parent - 1
    if is_transpose:
        return jnp.stack([column_indices, row_indices], axis=0)
    return jnp.stack([row_indices, column_indices], axis=0)


def match_padded(cost: jax.Array, target_valid: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Match predictions to fixed-size targets while excluding padded targets."""
    masked_cost = jnp.where(target_valid[None], cost.astype(jnp.float32), 1e6)
    row_indices, target_indices = hungarian_single(jax.lax.stop_gradient(masked_cost))
    return row_indices, target_indices, target_valid[target_indices]
