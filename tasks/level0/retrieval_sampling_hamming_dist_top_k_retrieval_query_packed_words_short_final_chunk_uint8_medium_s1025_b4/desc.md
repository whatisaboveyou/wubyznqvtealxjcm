# RetrievalSamplingHammingDistTopKRetrievalQueryPackedWordsShortFinalChunkUint8MediumS1025B4 Operator API

## Overview

Materialized Level0 task from `vllm-ascend` `npu_hamming_dist_top_k`.

## Source Semantics

- Family: `retrieval_sampling`
- Source path: `upstream/vllm-ascend/csrc/torch_binding.cpp`
- Sequence/layout/edge: `retrieval_query` / `packed_words` / `short_final_chunk`

## Contract

- Inputs: `hashq[B,Words], hashk_cache[Blocks,Words], hashk_cache_rope[Blocks,Words], topN, seq_len[B], chunk_size?, block_table[B,MaxBlocks]?, mask[B,Blocks]?, indices[B,Blocks]?`
- Outputs: `topk_indices[B,K]`

## Case Strategy

20 public cases vary short_final_chunk, packed_words, and retrieval_query while exercising contract fields [seq_len, chunk_size, max_seq_len]. Include a small readable case where seq_len % chunk_size != 0; final retrieval chunk masks padded key positions; seq_len leaves a final retrieval chunk shorter than chunk_size and the output tensor must ignore padded keys. The reference must numerically check outputs [topk_indices[B,K]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
