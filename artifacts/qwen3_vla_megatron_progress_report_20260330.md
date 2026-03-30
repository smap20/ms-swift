# Qwen3-VLA Megatron Progress Report

Date: 2026-03-30

## Scope

This document summarizes the VLA/Qwen3/Megatron work added during this debugging and benchmarking cycle.

It focuses on:

- what changed in the repo relative to the original state at the start of this effort
- what is working now
- what the current problems are
- what still needs to be done

Note: this report covers the VLA-related work. The repo may also contain other unrelated local modifications.

## Starting Point

At the beginning of this effort, the repo did not have a stable end-to-end Megatron VLA path for Qwen3 with credible PP support and benchmarking.

The main problems were:

- no reliable TP/PP parity validation for the Megatron VLA path
- PP inference and suffix-action execution had correctness issues
- action prediction was serialized per sample, which made batching ineffective
- the MFU path for real action prediction was far below the expected range
- two-node training-style runs with optimizer state were memory-bound and not practically usable

## What Changed In The Repo

### 1. Core VLA Integration

The repo now has a substantial VLA implementation for both Megatron and HF-side loading/bridging:

- [swift/megatron/model/mm_gpts/vla.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/mm_gpts/vla.py)
- [swift/model/models/vla.py](/mnt/ms-swift_workspace/ms-swift/swift/model/models/vla.py)
- [swift/megatron/model/mm_gpts/qwen3_vl.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/mm_gpts/qwen3_vl.py)
- [swift/megatron/model/mm_gpts/__init__.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/mm_gpts/__init__.py)
- [swift/model/models/__init__.py](/mnt/ms-swift_workspace/ms-swift/swift/model/models/__init__.py)
- [swift/template/templates/vla.py](/mnt/ms-swift_workspace/ms-swift/swift/template/templates/vla.py)
- [swift/template/templates/__init__.py](/mnt/ms-swift_workspace/ms-swift/swift/template/templates/__init__.py)
- [swift/model/constant.py](/mnt/ms-swift_workspace/ms-swift/swift/model/constant.py)
- [swift/template/constant.py](/mnt/ms-swift_workspace/ms-swift/swift/template/constant.py)
- [swift/megatron/model/constant.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/constant.py)
- [swift/megatron/model/model_config.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/model_config.py)
- [swift/megatron/model/gpt_model.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/gpt_model.py)

High-level differences from the original state:

- added Megatron VLA model registration and template/config plumbing
- added HF-side VLA model support used for loading, mapping, and validation
- added Qwen3-VL-specific integration for multimodal prefix embedding
- added shared-backbone routing mode where text attention is reused and the MLP path is action-specific

### 2. PP Correctness, Parity, And Scheduling

The repo now has working PP-specific fixes and diagnostics:

- [swift/megatron/utils/utils.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/utils/utils.py)
- [scripts/vla_pp_smoke.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_pp_smoke.py)
- [scripts/vla_parallel_parity.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_parallel_parity.py)
- [scripts/qwen3_vla_parity_check.py](/mnt/ms-swift_workspace/ms-swift/scripts/qwen3_vla_parity_check.py)
- [scripts/qwen3_vla_megatron_parity_dump.py](/mnt/ms-swift_workspace/ms-swift/scripts/qwen3_vla_megatron_parity_dump.py)
- [scripts/debug_vla_pp_local_partition_dump.py](/mnt/ms-swift_workspace/ms-swift/scripts/debug_vla_pp_local_partition_dump.py)

Major functional changes:

- fixed PP tensor-shape handoff for the VLA suffix path
- fixed PP broadcast behavior for non-contiguous tensors
- added deterministic parity harnesses
- verified exact TP1/PP1 vs TP1/PP2 parity on the corrected path

### 3. Batching, Joint Prefill, And Real Pipeline Utilization

The original action path was effectively per-sample. That is no longer the case.

Key code and harnesses:

- [swift/megatron/model/mm_gpts/vla.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/model/mm_gpts/vla.py)
- [scripts/vla_action_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_action_mfu.py)
- [scripts/vla_pp_prefix_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_pp_prefix_mfu.py)
- [scripts/vla_pp_prefix_mfu_launch.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_pp_prefix_mfu_launch.py)

Major functional differences:

- removed the pathological per-sample denoising loop for the main Megatron action path
- added batched action denoising with bucketing
- added joint prefix prefill for `num_inference_steps == 1`
- added real PP microbatch scheduling for the joint-prefill action path
- ensured the PP path sends one joint hidden-state stream instead of separate text and action streams

This was the main reason action MFU stopped being flatlined.

### 4. MFU / Diagnostic Harnesses

Several standalone diagnostic and MFU harnesses were added:

- [scripts/text_gpt_prefix_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/text_gpt_prefix_mfu.py)
- [scripts/qwen3_vl_prefix_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/qwen3_vl_prefix_mfu.py)
- [scripts/qwen3_vla_prefix_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/qwen3_vla_prefix_mfu.py)
- [scripts/vla_action_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_action_mfu.py)
- [scripts/vla_action_mfu_launch.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_action_mfu_launch.py)
- [scripts/vla_pp_prefix_mfu_grid_search.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_pp_prefix_mfu_grid_search.py)
- [scripts/vla_pp_prefix_mfu_sweep.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_pp_prefix_mfu_sweep.py)
- [scripts/qwen3_vla_32b_mfu_search.py](/mnt/ms-swift_workspace/ms-swift/scripts/qwen3_vla_32b_mfu_search.py)

These made it possible to separate:

- pure text kernel health
- pure VL prefix performance
- VLA prefix prefill performance
- real action-prediction performance
- single-node vs two-node effects

### 5. Distributed Lion Support

This is the most important late-stage change for two-node training-style MFU:

- [swift/megatron/utils/lion_optimizer.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/utils/lion_optimizer.py)
- [swift/megatron/utils/__init__.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/utils/__init__.py)
- [swift/megatron/arguments/megatron_args.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/arguments/megatron_args.py)
- [swift/megatron/trainers/base.py](/mnt/ms-swift_workspace/ms-swift/swift/megatron/trainers/base.py)
- [scripts/vla_action_mfu.py](/mnt/ms-swift_workspace/ms-swift/scripts/vla_action_mfu.py)

What changed relative to the original state:

- Lion is now a repo-supported optimizer option in the Megatron plumbing
- there is a distributed-Lion path instead of only a local benchmark adapter
- the working path uses Megatron's distributed precision-aware wrapper semantics and decoupled grads
- Lion state can be pre-initialized before timing so MFU reflects steady-state execution instead of lazy optimizer allocation

This is what made the two-node `TP=1, PP=8, DP=2` training-style run feasible.

### 6. CLI / Docs / Tests / Utilities

Additional support files were added or updated:

- [swift/cli/main.py](/mnt/ms-swift_workspace/ms-swift/swift/cli/main.py)
- [docs/source_en/Megatron-SWIFT/Command-line-parameters.md](/mnt/ms-swift_workspace/ms-swift/docs/source_en/Megatron-SWIFT/Command-line-parameters.md)
- [tests/models/test_vla.py](/mnt/ms-swift_workspace/ms-swift/tests/models/test_vla.py)
- [tests/models/test_vla_qwen3_local.py](/mnt/ms-swift_workspace/ms-swift/tests/models/test_vla_qwen3_local.py)
- [tests/models/test_vla_openpi_parity.py](/mnt/ms-swift_workspace/ms-swift/tests/models/test_vla_openpi_parity.py)
- [tests/general/test_cli_main.py](/mnt/ms-swift_workspace/ms-swift/tests/general/test_cli_main.py)

There are also several conversion, debug, and setup scripts under [scripts/](/mnt/ms-swift_workspace/ms-swift/scripts) and [examples/models/qwen3_vl/](/mnt/ms-swift_workspace/ms-swift/examples/models/qwen3_vl).

## What Works Now

### Correctness / Parity

- TP1/PP1 and TP1/PP2 were brought to exact parity for the deterministic smoke path.
- PP execution itself is now stable for the corrected VLA prefix/suffix path.
- The joint-prefill PP schedule is working for action prediction.

### Single-GPU / Single-Node Calibration

Useful calibration points established during this work:

- pure text `Qwen3-4B-Base` single-card MFU reached about `68%`
- `Qwen3-VL-4B` prefix prefill at similar context also landed in the high-`60%` range
- 4B VLA action joint-prefill around total context `2048` reached about `44.9%`
- 32B single-node PP prefill at long context showed the stack can exceed `40%` in the prefill-only regime

These numbers were important because they showed the kernels themselves were not the main issue.

### Two-Node Training-Style PP=8 Result

The current best validated result for the real two-node training-style benchmark is:

- model: `Qwen3-VL-32B-Instruct-Action`
- topology: `TP=1, PP=8, DP=2`
- optimizer: distributed Lion
- context: about `1K`
- `num_inference_steps=1`
- `micro_batch=1`
- `local_batch=128`
- `global_batch=256`
- `MFU = 15.99%`

Result file:

- [result.json](/tmp/vla_action_dist_lion_2node_32b_tp1_pp8_dp2_ctx1k_b128mb1_precaware_fix5/remote/batch_00128_mb_00001/result.json)

Sweep summary:

| Local batch | Global batch | MFU | Peak mem |
| --- | ---: | ---: | ---: |
| 4 | 8 | 7.51% | 60.90 GiB |
| 8 | 16 | 11.45% | 72.74 GiB |
| 16 | 32 | 13.85% | 72.94 GiB |
| 32 | 64 | 14.29% | 73.08 GiB |
| 64 | 128 | 15.48% | 73.18 GiB |
| 128 | 256 | 15.99% | 73.24 GiB |

## Problems That Still Exist

### 1. MFU Is Still Below The Target

The biggest open problem is still performance.

The current best two-node PP=8 training-style result is about `16%` MFU. That is materially better than the original broken state, but it is still well below the target range that motivated this work.

### 2. Stage-0 Vision Cost Is Still The Main Hotspot

The hottest stage is still the first PP stage because it owns the visual prefix path.

This is why:

- memory is dominated by the first stage
- many failed runs historically died first on remote rank 0/1
- peak memory stays close to the limit even after optimizer fixes

### 3. AdamW Is Still Not A Practical 32B Two-Node Path

The original AdamW path is still not in a good place for this topology.

Main blockers observed during the work:

- optimizer-state initialization pressure
- FP32 main-grad copies
- hot-stage memory exhaustion during step-time preparation

Lion solved the benchmarking feasibility problem, but AdamW is still not a good fit for the current 32B PP=8 two-node path.

### 4. Distributed Lion Is Still A Pragmatic Implementation, Not A Final One

The current distributed Lion support works, but it is still pragmatic rather than clean-room final.

Current limitations:

- it reuses Megatron's Adam-oriented wrapper path and swaps the inner optimizer
- it is benchmark-validated, not yet broadly production-validated
- checkpoint compatibility and broader trainer behavior were not exhaustively tested
- CPU offload is not implemented

### 5. Some Benchmark Signals Still Need Cleanup

Open quality issues in the benchmark path:

- `grad_norms` are `NaN` in the synthetic MFU runs
- the MFU numerator is still an estimate, not a full measured flop accounting for all vision work
- overlap grad-reduce / param-gather are disabled in the validated runs
- there are still pipeline stream-mismatch warnings in logs

### 6. The Repo Now Contains Many Experimental Scripts

The current worktree is useful, but it is noisy.

There are many one-off scripts for:

- parity
- dumps
- conversions
- MFU sweeps
- local debugging

They were useful for debugging, but they still need consolidation or cleanup.

## What Still Needs To Be Done

### Priority 1: Push PP=8 MFU Higher

The most immediate open performance task is to improve the `TP=1, PP=8, DP=2` training-style MFU beyond the current `~16%`.

The likely next levers are:

- continue the local-batch sweep beyond `128`
- run a clean micro-batch sweep on top of the new distributed-Lion path
- try overlap settings after the baseline is stable
- reduce stage-0 visual cost or rebalance work away from the first stage

### Priority 2: Make Distributed Lion Production-Grade

The current implementation should be cleaned up into something the repo can maintain long-term.

That means:

- formalizing the optimizer path instead of piggybacking on Adam assumptions
- validating save/load behavior
- validating trainer integration outside the benchmark harness
- deciding whether Lion is a benchmark-only tool or a supported training optimizer

### Priority 3: Decide Whether AdamW Must Be Supported For This Topology

If AdamW is required for the final training story, more work is still needed.

Likely directions:

- lower-precision optimizer-state handling
- real precision-aware optimizer use for the required path
- optimizer offload or other memory-saving strategies
- additional sharding changes

### Priority 4: Reduce VLA Stage-0 Pressure

The first PP stage is still the bottleneck. Remaining work could include:

- further vision checkpointing / chunking refinements
- better stage rebalancing
- restructuring the visual prefix path so less memory remains resident on stage 0
- removing avoidable HF-side overhead in the visual stack where possible

### Priority 5: Clean Up The Experimental Surface Area

Before this work is considered finished, the repo should be cleaned up:

- consolidate or remove one-off debug scripts
- keep only the benchmark harnesses that matter
- document the supported benchmark entrypoints
- add a concise user-facing doc for running the validated PP benchmarks

## Bottom Line

Compared with the original state, the repo is in a much better place:

- PP correctness is no longer broken
- action prediction is now actually batched
- joint-prefill PP scheduling works
- distributed Lion works on the two-node PP=8 topology
- two-node training-style MFU is now measurable and scales with local batch

The main unresolved issue is not bring-up anymore. It is performance.

The current best validated two-node result is about `16%` MFU for `TP=1, PP=8, DP=2`, which is a real improvement but still not the final target.
