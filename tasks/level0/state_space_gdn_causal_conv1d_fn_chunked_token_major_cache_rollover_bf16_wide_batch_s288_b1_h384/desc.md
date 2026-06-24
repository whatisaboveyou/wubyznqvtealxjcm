# StateSpaceGdnCausalConv1dFnChunkedTokenMajorCacheRolloverBf16WideBatchS288B1H384 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `causal_conv1d_fn`.

## Source Semantics

- Family: `state_space_gdn`
- Source path: `upstream/vllm-ascend/vllm_ascend/ops/triton/mamba/causal_conv1d.py`
- Sequence/layout/edge: `chunked` / `token_major` / `cache_rollover`

## Contract

- Inputs: `x[B,C,S]|x[C,CuS], weight[C,Width], bias[C]?, conv_states[Slots,C,Width-1]?, has_initial_state[B]?, cache_indices[B]?, query_start_loc[B+1]?`
- Outputs: `y[B,C,S]|y[C,CuS], conv_states_mutated_inplace[Slots,C,Width-1]?`

## Case Strategy

20 public cases vary cache_rollover, token_major, and chunked while exercising contract fields [x, conv_states, cache_indices, has_initial_state, query_start_loc]. Include a small readable case where cache_indices selects an existing conv_states slot; conv_states_mutated_inplace rolls in the newest token while preserving Width-1 history; the convolution cache shifts by one token and preserves exactly kernel_size-1 previous values. The reference must numerically check outputs [y[B,C,S]|y[C,CuS], conv_states_mutated_inplace[Slots,C,Width-1]?], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
