# StateSpaceGdnCausalConv1dFnChunkedChunkMajorKernelLongerThanSeqFp16MediumS3B3H128 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `causal_conv1d_fn`.

## Source Semantics

- Family: `state_space_gdn`
- Source path: `upstream/vllm-ascend/vllm_ascend/ops/triton/mamba/causal_conv1d.py`
- Sequence/layout/edge: `chunked` / `chunk_major` / `kernel_longer_than_seq`

## Contract

- Inputs: `x[B,C,S]|x[C,CuS], weight[C,Width], bias[C]?, conv_states[Slots,C,Width-1]?, has_initial_state[B]?, cache_indices[B]?, query_start_loc[B+1]?`
- Outputs: `y[B,C,S]|y[C,CuS], conv_states_mutated_inplace[Slots,C,Width-1]?`

## Case Strategy

20 public cases vary kernel_longer_than_seq, chunk_major, and chunked while exercising contract fields [activation, pad_slot_id]. Include a small readable case where kernel_longer_than_seq changes at least one contract input, attr, or metadata output; causal convolution kernel exceeds sequence length and reads only explicit initial cache entries. The reference must numerically check outputs [y[B,C,S]|y[C,CuS], conv_states_mutated_inplace[Slots,C,Width-1]?], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
