# StateSpaceGdnCausalConv1dFnChunkedTokenMajorCausalPaddingTailFp16WideBatchS310B2H256 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `causal_conv1d_fn`.

## Source Semantics

- Family: `state_space_gdn`
- Source path: `upstream/vllm-ascend/vllm_ascend/ops/triton/mamba/causal_conv1d.py`
- Sequence/layout/edge: `chunked` / `token_major` / `causal_padding_tail`

## Contract

- Inputs: `x[B,C,S]|x[C,CuS], weight[C,Width], bias[C]?, conv_states[Slots,C,Width-1]?, has_initial_state[B]?, cache_indices[B]?, query_start_loc[B+1]?`
- Outputs: `y[B,C,S]|y[C,CuS], conv_states_mutated_inplace[Slots,C,Width-1]?`

## Case Strategy

20 public cases vary causal_padding_tail, token_major, and chunked while exercising contract fields [activation, pad_slot_id]. Include a small readable case where seq_len % dilation != 0; initial_cache supplies kernel_size-1 left context values; causal padding supplies the final left-context entries when dilation reaches beyond the visible sequence. The reference must numerically check outputs [y[B,C,S]|y[C,CuS], conv_states_mutated_inplace[Slots,C,Width-1]?], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
