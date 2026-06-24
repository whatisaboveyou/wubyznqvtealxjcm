# DiffusionSparseAttentionBsaSparseAttentionV3ChunkedGridThwRfv3ProtectFirstFrameFp16ManyHeadsS1152B4Heads4Hd128Bs16 Operator API

## Overview

Materialized Level0 task from `MindIE-SD` `bsa_sparse_attention_v3`.

## Source Semantics

- Family: `diffusion_sparse_attention`
- Source path: `upstream/MindIE-SD/mindiesd/layers/flash_attn/sparse_flash_attn_rf_v3.py`
- Sequence/layout/edge: `chunked` / `grid_thw` / `rfv3_protect_first_frame`

## Contract

- Inputs: `query[B,H,S,D], key[B,H,S,D], value[B,H,S,Dv], cached_mask[B,H,QBlk,KBlk]?, latent_shape_q[3], latent_shape_k[3], txt_len`
- Outputs: `out[B,H,S,Dv], new_mask[B,H,QBlk,KBlk]`

## Case Strategy

20 public cases vary rfv3_protect_first_frame, grid_thw, and chunked while exercising contract fields [cached_mask, new_mask, protect_first_frame, latent_shape_q, latent_shape_k]. Include a small readable case where protect_first_frame is true with grid_thw multi-frame input; new_mask keeps first-frame blocks dense while later frames are sparse; RFv3 protect_first_frame keeps the first frame dense while later frames use generated sparse mask blocks. The reference must numerically check outputs [out[B,H,S,Dv], new_mask[B,H,QBlk,KBlk]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
