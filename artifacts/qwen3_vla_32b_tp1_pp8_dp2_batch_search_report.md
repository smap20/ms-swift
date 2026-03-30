# Qwen3-VL-32B 2-Node Batch Search Report

Date: 2026-03-30

## Configuration

- Model: `Qwen3-VL-32B-Instruct`
- Nodes: `2`
- Parallelism: `TP=1`, `PP=8`, `DP=2`
- GPUs: `16 x A800 80GB`
- Inference steps: `1`
- Dtype: `bfloat16`
- Master address: `172.17.1.17`
- NCCL env:
  - `NCCL_SOCKET_IFNAME=eth0`
  - `GLOO_SOCKET_IFNAME=eth0`
  - `NCCL_IB_GID_INDEX=3`
  - `NCCL_IB_DISABLE=0`
  - `NCCL_NET_GDR_LEVEL=2`
  - `NCCL_IB_QPS_PER_CONNECTION=4`
  - `NCCL_IB_TC=160`
  - `NCCL_IB_TIMEOUT=22`

## Result Summary

- Highest confirmed stable local batch size: `2048`
- Highest confirmed stable global batch size: `4096`
- `batch_size=4096` was started but then manually interrupted, so it is **not** counted as a valid failure.

## Confirmed Batch Results

| Local Batch | Global Batch | Status |
| --- | ---: | --- |
| 1 | 2 | Passed |
| 2 | 4 | Passed |
| 4 | 8 | Passed |
| 8 | 16 | Passed |
| 16 | 32 | Passed |
| 32 | 64 | Passed |
| 64 | 128 | Passed |
| 128 | 256 | Passed |
| 256 | 512 | Passed |
| 512 | 1024 | Passed |
| 1024 | 2048 | Passed |
| 2048 | 4096 | Passed |
| 4096 | 8192 | Interrupted manually; not a valid fail |

## Interpretation

- The largest fully verified batch from this session is `2048` per DP replica, or `4096` global.
- The run at `4096` local batch did not fail during the observed window, but it was explicitly stopped before completion.
- Because of that interruption, the current result is a lower bound, not a final upper bound.

## Source Artifacts

- Initial sweep report: `/tmp/vla_2node_batch_search_local/report.json`
- Extended sweep report: `/tmp/vla_2node_batch_search_local_ext/report.json`
- High-range partial report: `/tmp/vla_2node_batch_search_local_hi/report.partial.json`

## Notes

- MFU was not finalized in this session.
- All overlapping runs were stopped before closing this report.
