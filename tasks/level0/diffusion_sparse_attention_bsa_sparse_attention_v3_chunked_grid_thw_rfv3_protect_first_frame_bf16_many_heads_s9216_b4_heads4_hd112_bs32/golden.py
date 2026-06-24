#!/usr/bin/python3
# coding=utf-8

import sys
from pathlib import Path

import torch

_LEVEL0 = Path(__file__).resolve().parents[1]
if str(_LEVEL0) not in sys.path:
    sys.path.insert(0, str(_LEVEL0))

from _materialized_runtime import _reference

SOURCE_SYMBOL = "bsa_sparse_attention_v3"
INPUT_NAMES = ["query", "key", "value", "cached_mask", "latent_shape_q", "latent_shape_k"]
OUTPUT_EXPRS = [["B", "H", "S", "Dv"], ["B", "H", "QBlk", "KBlk"]]
OUTPUT_DTYPES = ["bfloat16", "int32"]

def diffusion_sparse_attention_bsa_sparse_attention_v3_chunked_grid_thw_rfv3_protect_first_frame_bf16_many_heads_s9216_b4_heads4_hd112_bs32(*args, **attrs):
    dims = dict({'tokens': 16, 'batch': 3, 'seq_len': 9215, 'rank': 8, 'hidden_dim': 32, 'intermediate_dim': 64, 'output_dim': 32, 'num_adapters': 3, 'experts': 4, 'topk': 2, 'q_dim': 448, 'kv_dim': 112, 'qkv_dim': 672, 'head_dim': 112, 'heads': 4, 'rope_dim': 32, 'words': 4, 'num_blocks': 31, 'max_blocks': 31, 'nodes': 16, 'capacity': 32, 'slots': 8, 'width': 48, 'cum_seq': 27645, 'endpoints': 4, 'requests': 3, 'block_size': 32, 'super_block_size': 32, 'slice_size': 16, 'slice_offset': 0, 'value_dim': 112, 'seq_len_2': 16, 'kv_seq_len': 16, 'q_blocks': 288, 'k_blocks': 1, 'devices': 4, 'moves': 4, 'groups': 2, 'steps': 4, 'segments': 4, 'frames': 8, 'height': 24, 'pool_size': 64, 'text_len': 128})
    if len(args) > 0 and torch.is_tensor(args[0]):
        if args[0].dim() > 0:
            dims['B'] = int(args[0].shape[0])
            dims['batch'] = int(args[0].shape[0])
        if args[0].dim() > 1:
            dims['H'] = int(args[0].shape[1])
            dims['hidden_dim'] = int(args[0].shape[1])
        if args[0].dim() > 2:
            dims['S'] = int(args[0].shape[2])
            dims['seq_len'] = int(args[0].shape[2])
        if args[0].dim() > 3:
            dims['D'] = int(args[0].shape[3])
            dims['head_dim'] = int(args[0].shape[3])
    if len(args) > 1 and torch.is_tensor(args[1]):
        if args[1].dim() > 0:
            dims['B'] = int(args[1].shape[0])
            dims['batch'] = int(args[1].shape[0])
        if args[1].dim() > 1:
            dims['H'] = int(args[1].shape[1])
            dims['hidden_dim'] = int(args[1].shape[1])
        if args[1].dim() > 2:
            dims['S'] = int(args[1].shape[2])
            dims['seq_len'] = int(args[1].shape[2])
        if args[1].dim() > 3:
            dims['D'] = int(args[1].shape[3])
            dims['head_dim'] = int(args[1].shape[3])
    if len(args) > 2 and torch.is_tensor(args[2]):
        if args[2].dim() > 0:
            dims['B'] = int(args[2].shape[0])
            dims['batch'] = int(args[2].shape[0])
        if args[2].dim() > 1:
            dims['H'] = int(args[2].shape[1])
            dims['hidden_dim'] = int(args[2].shape[1])
        if args[2].dim() > 2:
            dims['S'] = int(args[2].shape[2])
            dims['seq_len'] = int(args[2].shape[2])
        if args[2].dim() > 3:
            dims['Dv'] = int(args[2].shape[3])
            dims['value_dim'] = int(args[2].shape[3])
    if len(args) > 3 and torch.is_tensor(args[3]):
        if args[3].dim() > 0:
            dims['B'] = int(args[3].shape[0])
            dims['batch'] = int(args[3].shape[0])
        if args[3].dim() > 1:
            dims['H'] = int(args[3].shape[1])
            dims['hidden_dim'] = int(args[3].shape[1])
        if args[3].dim() > 2:
            dims['QBlk'] = int(args[3].shape[2])
            dims['q_blocks'] = int(args[3].shape[2])
        if args[3].dim() > 3:
            dims['KBlk'] = int(args[3].shape[3])
            dims['k_blocks'] = int(args[3].shape[3])
    if len(args) > 4 and torch.is_tensor(args[4]):
        if args[4].dim() > 0:
            dims['3'] = int(args[4].shape[0])
    if len(args) > 5 and torch.is_tensor(args[5]):
        if args[5].dim() > 0:
            dims['3'] = int(args[5].shape[0])
    return _reference(SOURCE_SYMBOL, INPUT_NAMES, OUTPUT_EXPRS, OUTPUT_DTYPES, args, attrs, dims)
