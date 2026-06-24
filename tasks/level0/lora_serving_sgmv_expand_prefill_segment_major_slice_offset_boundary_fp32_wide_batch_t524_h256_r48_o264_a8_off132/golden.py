#!/usr/bin/python3
# coding=utf-8

import sys
from pathlib import Path

import torch

_LEVEL0 = Path(__file__).resolve().parents[1]
if str(_LEVEL0) not in sys.path:
    sys.path.insert(0, str(_LEVEL0))

from _materialized_runtime import _reference

SOURCE_SYMBOL = "sgmv_expand"
INPUT_NAMES = ["x", "weight", "lora_indices", "seq_len", "y"]
OUTPUT_EXPRS = [["T", "O"]]
OUTPUT_DTYPES = ["float32"]

def lora_serving_sgmv_expand_prefill_segment_major_slice_offset_boundary_fp32_wide_batch_t524_h256_r48_o264_a8_off132(*args, **attrs):
    dims = dict({'tokens': 523, 'batch': 1, 'seq_len': 15, 'rank': 48, 'hidden_dim': 256, 'intermediate_dim': 64, 'output_dim': 264, 'num_adapters': 8, 'experts': 4, 'topk': 2, 'q_dim': 64, 'kv_dim': 32, 'qkv_dim': 128, 'head_dim': 32, 'heads': 2, 'rope_dim': 32, 'words': 4, 'num_blocks': 31, 'max_blocks': 31, 'nodes': 16, 'capacity': 32, 'slots': 8, 'width': 4, 'cum_seq': 64, 'endpoints': 4, 'requests': 3, 'block_size': 4, 'super_block_size': 32, 'slice_size': 132, 'slice_offset': 132, 'value_dim': 32, 'seq_len_2': 16, 'kv_seq_len': 16, 'q_blocks': 4, 'k_blocks': 4, 'devices': 4, 'moves': 4, 'groups': 2, 'steps': 4, 'segments': 5})
    if len(args) > 0 and torch.is_tensor(args[0]):
        if args[0].dim() > 0:
            dims['T'] = int(args[0].shape[0])
            dims['tokens'] = int(args[0].shape[0])
        if args[0].dim() > 1:
            dims['R'] = int(args[0].shape[1])
            dims['rank'] = int(args[0].shape[1])
    if len(args) > 1 and torch.is_tensor(args[1]):
        if args[1].dim() > 0:
            dims['N'] = int(args[1].shape[0])
            dims['num_adapters'] = int(args[1].shape[0])
        if args[1].dim() > 1:
            dims['O'] = int(args[1].shape[1])
            dims['output_dim'] = int(args[1].shape[1])
        if args[1].dim() > 2:
            dims['R'] = int(args[1].shape[2])
            dims['rank'] = int(args[1].shape[2])
    if len(args) > 2 and torch.is_tensor(args[2]):
        if args[2].dim() > 0:
            dims['Segments'] = int(args[2].shape[0])
            dims['segments'] = int(args[2].shape[0])
    if len(args) > 3 and torch.is_tensor(args[3]):
        if args[3].dim() > 0:
            dims['Segments'] = int(args[3].shape[0])
            dims['segments'] = int(args[3].shape[0])
    if len(args) > 4 and torch.is_tensor(args[4]):
        if args[4].dim() > 0:
            dims['T'] = int(args[4].shape[0])
            dims['tokens'] = int(args[4].shape[0])
        if args[4].dim() > 1:
            dims['O'] = int(args[4].shape[1])
            dims['output_dim'] = int(args[4].shape[1])
    return _reference(SOURCE_SYMBOL, INPUT_NAMES, OUTPUT_EXPRS, OUTPUT_DTYPES, args, attrs, dims)
