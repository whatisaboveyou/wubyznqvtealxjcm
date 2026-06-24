# RetrievalSamplingHammingDistTopKRetrievalQueryPackedWordsMaskExclusionUint8MediumS1015B1 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_hamming_dist_top_k`.

## Source Semantics

- Family: `retrieval_sampling`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `retrieval_query` / `packed_words` / `mask_exclusion`

## Contract

- Inputs: `hashq[B,Words], hashk_cache[Blocks,Words], hashk_cache_rope[Blocks,Words], topN, seq_len[B], chunk_size?, block_table[B,MaxBlocks]?, mask[B,Blocks]?, indices[B,Blocks]?`
- Outputs: `topk_indices[B,K]`

## Case Strategy

20 public cases vary mask_exclusion, packed_words, and retrieval_query while exercising contract fields [mask, indices]. Include a small readable case where mask excludes interior keys; returned top-k tensor never selects masked keys; mask excludes interior key rows and the returned top-k tensor must not select masked keys. The reference must numerically check outputs [topk_indices[B,K]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
