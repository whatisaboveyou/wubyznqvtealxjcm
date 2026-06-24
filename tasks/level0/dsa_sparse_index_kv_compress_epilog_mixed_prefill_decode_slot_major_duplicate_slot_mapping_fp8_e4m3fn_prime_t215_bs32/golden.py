#!/usr/bin/python3
# coding=utf-8

import sys
from pathlib import Path

import torch

_LEVEL0 = Path(__file__).resolve().parents[1]
if str(_LEVEL0) not in sys.path:
    sys.path.insert(0, str(_LEVEL0))

from _materialized_runtime import _reference

SOURCE_SYMBOL = "kv_compress_epilog"
INPUT_NAMES = ["kv_compress_cache", "x", "slot_mapping"]
OUTPUT_EXPRS = [["Slots", "Groups", "D"]]
OUTPUT_DTYPES = ["float32"]

def dsa_sparse_index_kv_compress_epilog_mixed_prefill_decode_slot_major_duplicate_slot_mapping_fp8_e4m3fn_prime_t215_bs32(*args, **attrs):
    dims = dict({'tokens': 214, 'batch': 1, 'seq_len': 15, 'rank': 8, 'hidden_dim': 32, 'intermediate_dim': 64, 'output_dim': 32, 'num_adapters': 3, 'experts': 4, 'topk': 2, 'q_dim': 64, 'kv_dim': 32, 'qkv_dim': 128, 'head_dim': 32, 'heads': 2, 'rope_dim': 32, 'words': 4, 'num_blocks': 31, 'max_blocks': 31, 'nodes': 16, 'capacity': 32, 'slots': 134, 'width': 4, 'cum_seq': 64, 'endpoints': 4, 'requests': 3, 'block_size': 32, 'super_block_size': 32, 'slice_size': 16, 'slice_offset': 0, 'value_dim': 32, 'seq_len_2': 16, 'kv_seq_len': 16, 'q_blocks': 4, 'k_blocks': 4, 'devices': 4, 'moves': 4, 'groups': 8, 'steps': 4, 'segments': 4, 'group_dim': 32, 'quant_group_size': 256})
    if len(args) > 0 and torch.is_tensor(args[0]):
        if args[0].dim() > 0:
            dims['Slots'] = int(args[0].shape[0])
            dims['slots'] = int(args[0].shape[0])
        if args[0].dim() > 1:
            dims['Groups'] = int(args[0].shape[1])
            dims['groups'] = int(args[0].shape[1])
        if args[0].dim() > 2:
            dims['D'] = int(args[0].shape[2])
            dims['head_dim'] = int(args[0].shape[2])
    if len(args) > 1 and torch.is_tensor(args[1]):
        if args[1].dim() > 0:
            dims['T'] = int(args[1].shape[0])
            dims['tokens'] = int(args[1].shape[0])
        if args[1].dim() > 1:
            dims['Groups'] = int(args[1].shape[1])
            dims['groups'] = int(args[1].shape[1])
        if args[1].dim() > 2:
            dims['D'] = int(args[1].shape[2])
            dims['head_dim'] = int(args[1].shape[2])
    if len(args) > 2 and torch.is_tensor(args[2]):
        if args[2].dim() > 0:
            dims['T'] = int(args[2].shape[0])
            dims['tokens'] = int(args[2].shape[0])
    return _reference(SOURCE_SYMBOL, INPUT_NAMES, OUTPUT_EXPRS, OUTPUT_DTYPES, args, attrs, dims)
