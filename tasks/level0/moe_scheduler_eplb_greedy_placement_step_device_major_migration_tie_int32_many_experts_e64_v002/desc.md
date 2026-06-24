# MoeSchedulerEplbGreedyPlacementStepDeviceMajorMigrationTieInt32ManyExpertsE64V002 Operator API

## Overview

Materialized Level0 task from `MindIE-SD` `eplb_greedy`.

## Source Semantics

- Family: `moe_scheduler`
- Source path: `upstream/MindIE-SD/mindiesd/eplb/greedy_algorithm.py`
- Sequence/layout/edge: `placement_step` / `device_major` / `migration_tie`

## Contract

- Inputs: `response_device_token_counts[Devices,E], device_to_expert[Devices,E], world_size, expert_num, max_move, redundant`
- Outputs: `update_flag, device_indices[Moves], local_expert_indices[Moves], local_expert_list[Devices,E], expert_trans_tensor[Moves,3]`

## Case Strategy

20 public cases vary migration_tie, device_major, and placement_step while exercising contract fields [response_device_token_counts, device_to_expert, device_indices, local_expert_indices]. Include a small readable case where response_device_token_counts creates equal balance-gain candidates; device_to_expert and expert ids fix deterministic migration order; response_device_token_counts creates equal balance-gain migration candidates and device_to_expert fixes stable ordering. The reference must numerically check outputs [update_flag, device_indices[Moves], local_expert_indices[Moves]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
