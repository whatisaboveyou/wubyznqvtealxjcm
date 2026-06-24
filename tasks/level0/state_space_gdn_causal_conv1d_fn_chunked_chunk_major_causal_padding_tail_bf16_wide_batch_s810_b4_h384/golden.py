#!/usr/bin/python3
# coding=utf-8

import sys
from pathlib import Path

import torch

_LEVEL0 = Path(__file__).resolve().parents[1]
if str(_LEVEL0) not in sys.path:
    sys.path.insert(0, str(_LEVEL0))

from _materialized_runtime import _reference

SOURCE_SYMBOL = "causal_conv1d_fn"
INPUT_NAMES = ["x", "weight", "bias", "conv_states", "has_initial_state", "cache_indices", "query_start_loc"]
OUTPUT_EXPRS = [["B", "C", "S"], ["Slots", "C", "Width-1"]]
OUTPUT_DTYPES = ["bfloat16", "bfloat16"]

def state_space_gdn_causal_conv1d_fn_chunked_chunk_major_causal_padding_tail_bf16_wide_batch_s810_b4_h384(*args, **attrs):
    dims = dict({'tokens': 16, 'batch': 3, 'seq_len': 809, 'rank': 8, 'hidden_dim': 384, 'intermediate_dim': 64, 'output_dim': 32, 'num_adapters': 3, 'experts': 4, 'topk': 2, 'q_dim': 64, 'kv_dim': 32, 'qkv_dim': 128, 'head_dim': 32, 'heads': 2, 'rope_dim': 32, 'words': 4, 'num_blocks': 31, 'max_blocks': 31, 'nodes': 16, 'capacity': 32, 'slots': 8, 'width': 7, 'cum_seq': 2427, 'endpoints': 4, 'requests': 3, 'block_size': 4, 'super_block_size': 32, 'slice_size': 16, 'slice_offset': 0, 'value_dim': 32, 'seq_len_2': 16, 'kv_seq_len': 16, 'q_blocks': 4, 'k_blocks': 4, 'devices': 4, 'moves': 4, 'groups': 2, 'steps': 4, 'segments': 4, 'cache_width': 6, 'state_slots': 11})
    if len(args) > 0 and torch.is_tensor(args[0]):
        if args[0].dim() > 0:
            dims['B'] = int(args[0].shape[0])
            dims['batch'] = int(args[0].shape[0])
        if args[0].dim() > 1:
            dims['C'] = int(args[0].shape[1])
        if args[0].dim() > 2:
            dims['S'] = int(args[0].shape[2])
            dims['seq_len'] = int(args[0].shape[2])
    if len(args) > 1 and torch.is_tensor(args[1]):
        if args[1].dim() > 0:
            dims['C'] = int(args[1].shape[0])
        if args[1].dim() > 1:
            dims['Width'] = int(args[1].shape[1])
            dims['width'] = int(args[1].shape[1])
    if len(args) > 2 and torch.is_tensor(args[2]):
        if args[2].dim() > 0:
            dims['C'] = int(args[2].shape[0])
    if len(args) > 3 and torch.is_tensor(args[3]):
        if args[3].dim() > 0:
            dims['Slots'] = int(args[3].shape[0])
            dims['slots'] = int(args[3].shape[0])
        if args[3].dim() > 1:
            dims['C'] = int(args[3].shape[1])
        if args[3].dim() > 2:
            dims['Width-1'] = int(args[3].shape[2])
    if len(args) > 4 and torch.is_tensor(args[4]):
        if args[4].dim() > 0:
            dims['B'] = int(args[4].shape[0])
            dims['batch'] = int(args[4].shape[0])
    if len(args) > 5 and torch.is_tensor(args[5]):
        if args[5].dim() > 0:
            dims['B'] = int(args[5].shape[0])
            dims['batch'] = int(args[5].shape[0])
    if len(args) > 6 and torch.is_tensor(args[6]):
        if args[6].dim() > 0:
            dims['B+1'] = int(args[6].shape[0])
    return _reference(SOURCE_SYMBOL, INPUT_NAMES, OUTPUT_EXPRS, OUTPUT_DTYPES, args, attrs, dims)
