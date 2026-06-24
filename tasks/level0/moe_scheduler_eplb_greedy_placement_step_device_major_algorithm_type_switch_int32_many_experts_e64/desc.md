# MoeSchedulerEplbGreedyPlacementStepDeviceMajorAlgorithmTypeSwitchInt32ManyExpertsE64 Operator API

## Overview

Materialized Level0 task from `MindIE-SD` `eplb_greedy`.

## Source Semantics

- Family: `moe_scheduler`
- Source path: `upstream/MindIE-SD/mindiesd/eplb/greedy_algorithm.py`
- Sequence/layout/edge: `placement_step` / `device_major` / `algorithm_type_switch`

## Contract

- Inputs: `response_device_token_counts[Devices,E], device_to_expert[Devices,E], world_size, expert_num, max_move, redundant`
- Outputs: `update_flag, device_indices[Moves], local_expert_indices[Moves], local_expert_list[Devices,E], expert_trans_tensor[Moves,3]`

## Case Strategy

20 public cases vary algorithm_type_switch, device_major, and placement_step while exercising contract fields [algorithm_type, device_indices, local_expert_indices, expert_trans_tensor]. Include a small readable case where algorithm_type toggles the CPU greedy load-ordering policy; even values select heaviest-device-first ordering and odd values select lightest-device-first ordering; expert_trans_tensor and device_indices follow that load-order policy. The reference must numerically check outputs [update_flag, device_indices[Moves], local_expert_indices[Moves]], not only the primary tensor.

## Golden Code

See `golden.py` in this directory.
