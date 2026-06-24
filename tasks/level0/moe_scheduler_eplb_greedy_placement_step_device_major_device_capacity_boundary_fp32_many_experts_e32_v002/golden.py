#!/usr/bin/python3
# coding=utf-8

import sys
from pathlib import Path

import torch

_LEVEL0 = Path(__file__).resolve().parents[1]
if str(_LEVEL0) not in sys.path:
    sys.path.insert(0, str(_LEVEL0))

from _materialized_runtime import _reference

SOURCE_SYMBOL = "eplb_greedy"
INPUT_NAMES = ["response_device_token_counts", "device_to_expert"]
OUTPUT_EXPRS = [["1"], ["Moves"], ["Moves"], ["Devices", "E"], ["Moves", "3"]]
OUTPUT_DTYPES = ["int32", "int32", "int32", "float32", "float32"]

def moe_scheduler_eplb_greedy_placement_step_device_major_device_capacity_boundary_fp32_many_experts_e32_v002(*args, **attrs):
    dims = dict({'tokens': 16, 'batch': 1, 'seq_len': 15, 'rank': 8, 'hidden_dim': 32, 'intermediate_dim': 64, 'output_dim': 32, 'num_adapters': 3, 'experts': 32, 'topk': 2, 'q_dim': 64, 'kv_dim': 32, 'qkv_dim': 128, 'head_dim': 32, 'heads': 2, 'rope_dim': 32, 'words': 4, 'num_blocks': 31, 'max_blocks': 31, 'nodes': 16, 'capacity': 32, 'slots': 8, 'width': 4, 'cum_seq': 64, 'endpoints': 4, 'requests': 3, 'block_size': 4, 'super_block_size': 32, 'slice_size': 16, 'slice_offset': 0, 'value_dim': 32, 'seq_len_2': 16, 'kv_seq_len': 16, 'q_blocks': 4, 'k_blocks': 4, 'devices': 4, 'moves': 4, 'groups': 2, 'steps': 4, 'segments': 4, 'max_move': 32, 'redundant': 2, 'traffic_scale': 176})
    if len(args) > 0 and torch.is_tensor(args[0]):
        if args[0].dim() > 0:
            dims['Devices'] = int(args[0].shape[0])
            dims['devices'] = int(args[0].shape[0])
        if args[0].dim() > 1:
            dims['E'] = int(args[0].shape[1])
            dims['experts'] = int(args[0].shape[1])
    if len(args) > 1 and torch.is_tensor(args[1]):
        if args[1].dim() > 0:
            dims['Devices'] = int(args[1].shape[0])
            dims['devices'] = int(args[1].shape[0])
        if args[1].dim() > 1:
            dims['E'] = int(args[1].shape[1])
            dims['experts'] = int(args[1].shape[1])
    return _reference(SOURCE_SYMBOL, INPUT_NAMES, OUTPUT_EXPRS, OUTPUT_DTYPES, args, attrs, dims)
