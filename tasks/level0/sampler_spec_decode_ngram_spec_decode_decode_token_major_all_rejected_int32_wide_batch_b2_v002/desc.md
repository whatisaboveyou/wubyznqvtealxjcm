# SamplerSpecDecodeNgramSpecDecodeDecodeTokenMajorAllRejectedInt32WideBatchB2V002 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_ngram_spec_decode`.

## Source Semantics

- Family: `sampler_spec_decode`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `decode` / `token_major` / `all_rejected`

## Contract

- Inputs: `token_ids[B,Len], num_tokens_no_spec[B], sampled_token_ids[B], discard_request_mask[B]`
- Outputs: `token_ids_mutated_inplace[B,Len], next_token_ids[B], draft_token_ids[B,K], num_valid_draft_tokens[B]`

## Case Strategy

20 public cases vary all_rejected, token_major, and decode while exercising contract fields [discard_request_mask, sampled_token_ids]. Include a small readable case where discard_request_mask is true for all rows; num_valid_draft_tokens is zero and next_token_ids comes from sampled_token_ids fallback; discard_request_mask marks every request discarded and num_valid_draft_tokens must be zero. The reference must numerically check outputs [token_ids_mutated_inplace[B,Len], next_token_ids[B], draft_token_ids[B,K]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
