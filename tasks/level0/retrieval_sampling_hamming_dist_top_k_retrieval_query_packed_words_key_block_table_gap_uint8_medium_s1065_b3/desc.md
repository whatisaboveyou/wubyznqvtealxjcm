# RetrievalSamplingHammingDistTopKRetrievalQueryPackedWordsKeyBlockTableGapUint8MediumS1065B3 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_hamming_dist_top_k`.

## Source Semantics

- Family: `retrieval_sampling`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `retrieval_query` / `packed_words` / `key_block_table_gap`

## Contract

- Inputs: `hashq[B,Words], hashk_cache[Blocks,Words], hashk_cache_rope[Blocks,Words], topN, seq_len[B], chunk_size?, block_table[B,MaxBlocks]?, mask[B,Blocks]?, indices[B,Blocks]?`
- Outputs: `topk_indices[B,K]`

## Case Strategy

20 public cases vary key_block_table_gap, packed_words, and retrieval_query while exercising contract fields [block_table, indices, seq_len]. Include a small readable case where key_block_table contains non-monotonic physical block ids; logical retrieval order is preserved; key_block_table contains gaps or repeated physical blocks and retrieval follows logical block order. The reference must numerically check outputs [topk_indices[B,K]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
