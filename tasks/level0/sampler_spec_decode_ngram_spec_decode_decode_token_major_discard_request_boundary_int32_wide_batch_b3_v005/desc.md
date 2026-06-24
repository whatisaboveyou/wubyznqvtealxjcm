# SamplerSpecDecodeNgramSpecDecodeDecodeTokenMajorDiscardRequestBoundaryInt32WideBatchB3V005 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_ngram_spec_decode`.

## Source Semantics

- Family: `sampler_spec_decode`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `decode` / `token_major` / `discard_request_boundary`

## Contract

- Inputs: `token_ids[B,Len], num_tokens_no_spec[B], sampled_token_ids[B], discard_request_mask[B]`
- Outputs: `token_ids_mutated_inplace[B,Len], next_token_ids[B], draft_token_ids[B,K], num_valid_draft_tokens[B]`

## Case Strategy

20 public cases vary discard_request_boundary, token_major, and decode while exercising contract fields [discard_request_mask, token_ids, sampled_token_ids]. Include a small readable case where discard_request_mask toggles a boundary row; token_ids_mutated_inplace changes only non-discarded rows; discard_request_mask toggles only selected rows while token_ids in non-discarded rows are updated in place. The reference must numerically check outputs [token_ids_mutated_inplace[B,Len], next_token_ids[B], draft_token_ids[B,K]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
