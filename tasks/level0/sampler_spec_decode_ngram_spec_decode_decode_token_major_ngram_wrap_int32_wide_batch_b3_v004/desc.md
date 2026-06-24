# SamplerSpecDecodeNgramSpecDecodeDecodeTokenMajorNgramWrapInt32WideBatchB3V004 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_ngram_spec_decode`.

## Source Semantics

- Family: `sampler_spec_decode`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `decode` / `token_major` / `ngram_wrap`

## Contract

- Inputs: `token_ids[B,Len], num_tokens_no_spec[B], sampled_token_ids[B], discard_request_mask[B]`
- Outputs: `token_ids_mutated_inplace[B,Len], next_token_ids[B], draft_token_ids[B,K], num_valid_draft_tokens[B]`

## Case Strategy

20 public cases vary ngram_wrap, token_major, and decode while exercising contract fields [token_ids, sampled_token_ids, min_n, max_n, k]. Include a small readable case where token_ids context reaches min_n/max_n boundary; draft_token_ids length follows k without reading beyond token_ids; ngram search reaches the min_n/max_n context boundary while draft_token_ids and num_valid_draft_tokens remain exact. The reference must numerically check outputs [token_ids_mutated_inplace[B,Len], next_token_ids[B], draft_token_ids[B,K]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
