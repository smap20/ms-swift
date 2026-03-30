#!/usr/bin/env python3
import argparse
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]

COMMON_ENV = {
    'OMP_NUM_THREADS': '1',
    'NCCL_SOCKET_IFNAME': 'eth0',
    'GLOO_SOCKET_IFNAME': 'eth0',
    'NCCL_IB_GID_INDEX': '3',
    'NCCL_IB_DISABLE': '0',
    'NCCL_NET_GDR_LEVEL': '2',
    'NCCL_IB_QPS_PER_CONNECTION': '4',
    'NCCL_IB_TC': '160',
    'NCCL_IB_TIMEOUT': '22',
}


def env_prefix(env):
    return ' '.join(f'{k}={v}' for k, v in env.items())


def repo_venv_nvidia_lib_path() -> str | None:
    candidates = sorted((REPO / '.venv' / 'lib').glob('python*/site-packages/nvidia/*/lib'))
    if not candidates:
        return None
    return ':'.join(str(path) for path in candidates)


def wait_port(host, port, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        sock = socket.socket()
        sock.settimeout(1)
        try:
            sock.connect((host, port))
            return True
        except Exception:
            time.sleep(0.5)
        finally:
            try:
                sock.close()
            except Exception:
                pass
    return False


def ssh_text(host: str, cmd: str, check=True):
    proc = subprocess.run(['ssh', host, cmd], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f'ssh failed: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
    return proc.stdout


def terminate_local_proc(proc: subprocess.Popen | None):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def cleanup_remote(host: str, master_port: int):
    cleanup_cmd = (
        "bash -lc "
        f"\"pkill -f 'master_port={master_port}' || true; "
        "sleep 2; "
        f"pkill -9 -f 'master_port={master_port}' || true\""
    )
    ssh_text(host, cleanup_cmd, check=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--script', type=Path, default=REPO / 'scripts' / 'vla_action_mfu.py')
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--remote-host', default='poke-a800-2')
    parser.add_argument('--master-addr', default='172.17.1.17')
    parser.add_argument('--master-port', type=int, required=True)
    parser.add_argument('--cuda-visible-devices', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--nproc-per-node', type=int, default=8)
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--micro-batch-size', type=int, default=None)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=8)
    parser.add_argument('--torch-dtype', default='bfloat16')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--target-seq-len', type=int, default=1997)
    parser.add_argument('--num-inference-steps', type=int, default=1)
    parser.add_argument('--warmup-iters', type=int, default=1)
    parser.add_argument('--measure-iters', type=int, default=2)
    parser.add_argument('--attention-backend', choices=['flash', 'local', 'unfused', 'fused', 'auto'], default='auto')
    parser.add_argument('--attn-impl', default='flash_attn')
    parser.add_argument('--qwen3-vl-rmsnorm-mode', choices=['optimized', 'python'], default='optimized')
    parser.add_argument('--vlm-attention-mode', choices=['causal', 'bidirectional'], default='causal')
    parser.add_argument('--action-route-mode', choices=['expert', 'shared_backbone_mlp'], default='shared_backbone_mlp')
    parser.add_argument('--schedule-mode', choices=['inference', 'train_1f1b', 'train_1f1b_adamw'], default='train_1f1b_adamw')
    parser.add_argument('--optimizer-kind', choices=['adam', 'lion'], default='adam')
    parser.add_argument('--use-distributed-optimizer', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--use-precision-aware-optimizer', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--main-grads-dtype', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--main-params-dtype', choices=['fp32', 'fp16'], default='fp32')
    parser.add_argument('--exp-avg-dtype', choices=['fp32', 'fp16', 'bf16', 'fp8'], default='fp32')
    parser.add_argument('--exp-avg-sq-dtype', choices=['fp32', 'fp16', 'bf16', 'fp8'], default='fp32')
    parser.add_argument('--overlap-grad-reduce', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--overlap-param-gather', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--vit-gradient-checkpointing', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--recompute-granularity', choices=['selective', 'full', 'none'], default=None)
    parser.add_argument('--recompute-method', choices=['uniform', 'block'], default=None)
    parser.add_argument('--recompute-num-layers', type=int, default=None)
    parser.add_argument('--local-root', type=Path, required=True)
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--timeout-sec', type=int, default=3600)
    parser.add_argument('--sync-script', action='store_true')
    args = parser.parse_args()

    script_path = args.script.expanduser().resolve()
    args.local_root.mkdir(parents=True, exist_ok=True)
    run_dir = args.local_root / f'batch_{args.batch_size:05d}_mb_{(args.micro_batch_size or args.batch_size):05d}'
    run_dir.mkdir(parents=True, exist_ok=True)
    local_log = run_dir / 'local.log'
    local_report = run_dir / 'report.json'
    remote_dir = f'{args.remote_root}/batch_{args.batch_size:05d}_mb_{(args.micro_batch_size or args.batch_size):05d}'
    remote_log = f'{remote_dir}/remote.log'
    remote_result = f'{remote_dir}/result.json'
    remote_script = str(script_path)

    env = dict(COMMON_ENV)
    env['CUDA_VISIBLE_DEVICES'] = args.cuda_visible_devices
    venv_nvidia_libs = repo_venv_nvidia_lib_path()
    if venv_nvidia_libs:
        current_ld_library_path = os.environ.get('LD_LIBRARY_PATH')
        env['LD_LIBRARY_PATH'] = (
            f'{venv_nvidia_libs}:{current_ld_library_path}' if current_ld_library_path else venv_nvidia_libs
        )

    if args.sync_script:
        ssh_text(args.remote_host, f'mkdir -p {Path(remote_script).parent}')
        subprocess.run(['scp', str(script_path), f'{args.remote_host}:{remote_script}'], check=True)

    ssh_text(args.remote_host, f'rm -rf {remote_dir} && mkdir -p {remote_dir}')

    worker_args = (
        f'{remote_script} '
        f'--model-dir {args.model_dir.expanduser().resolve()} '
        f'--tp-size {args.tp_size} '
        f'--pp-size {args.pp_size} '
        f'--torch-dtype {args.torch_dtype} '
        f'--batch-size {args.batch_size} '
        f"{f'--micro-batch-size {args.micro_batch_size} ' if args.micro_batch_size is not None else ''}"
        f'--image-size {args.image_size} '
        f'--prompt {json.dumps(args.prompt)} '
        f"{f'--target-seq-len {args.target_seq_len} ' if args.target_seq_len is not None else ''}"
        f'--num-inference-steps {args.num_inference_steps} '
        f'--warmup-iters {args.warmup_iters} '
        f'--measure-iters {args.measure_iters} '
        f'--attention-backend {args.attention_backend} '
        f'--attn-impl {args.attn_impl} '
        f'--qwen3-vl-rmsnorm-mode {args.qwen3_vl_rmsnorm_mode} '
        f'--vlm-attention-mode {args.vlm_attention_mode} '
        f'--action-route-mode {args.action_route_mode} '
        f'--schedule-mode {args.schedule_mode} '
        f'--optimizer-kind {args.optimizer_kind} '
        f"{'--use-distributed-optimizer ' if args.use_distributed_optimizer else '--no-use-distributed-optimizer '}"
        f"{'--use-precision-aware-optimizer ' if args.use_precision_aware_optimizer else '--no-use-precision-aware-optimizer '}"
        f'--main-grads-dtype {args.main_grads_dtype} '
        f'--main-params-dtype {args.main_params_dtype} '
        f'--exp-avg-dtype {args.exp_avg_dtype} '
        f'--exp-avg-sq-dtype {args.exp_avg_sq_dtype} '
        f"{'--overlap-grad-reduce ' if args.overlap_grad_reduce else '--no-overlap-grad-reduce '}"
        f"{'--overlap-param-gather ' if args.overlap_param_gather else '--no-overlap-param-gather '}"
        f"{'--vit-gradient-checkpointing ' if args.vit_gradient_checkpointing else '--no-vit-gradient-checkpointing '}"
        f"{f'--recompute-granularity {args.recompute_granularity} ' if args.recompute_granularity is not None else ''}"
        f"{f'--recompute-method {args.recompute_method} ' if args.recompute_method is not None else ''}"
        f"{f'--recompute-num-layers {args.recompute_num_layers} ' if args.recompute_num_layers is not None else ''}"
        f'--result-file {remote_result}'
    )

    remote_cmd = (
        f'cd {REPO} && mkdir -p {remote_dir} && '
        f'{env_prefix(env)} .venv/bin/torchrun '
        f'--nnodes=2 --node_rank=0 --nproc-per-node={args.nproc_per_node} '
        f'--master_addr={args.master_addr} --master_port={args.master_port} '
        f'{worker_args} > {remote_log} 2>&1'
    )
    local_cmd = (
        f'cd {REPO} && {env_prefix(env)} .venv/bin/torchrun '
        f'--nnodes=2 --node_rank=1 --nproc-per-node={args.nproc_per_node} '
        f'--master_addr={args.master_addr} --master_port={args.master_port} '
        f'{worker_args} > {local_log} 2>&1'
    )

    remote_proc = subprocess.Popen(['ssh', args.remote_host, remote_cmd], start_new_session=True)
    local_proc = None
    local_rc = None
    remote_rc = None
    timed_out = False
    try:
        if not wait_port(args.master_addr, args.master_port, timeout=30):
            raise RuntimeError('remote rendezvous port did not open')
        local_proc = subprocess.Popen(
            ['/bin/bash', '-lc', local_cmd],
            cwd=REPO,
            start_new_session=True,
        )
        deadline = time.time() + args.timeout_sec
        while True:
            local_rc = local_proc.poll()
            remote_rc = remote_proc.poll()
            if local_rc is not None and remote_rc is not None:
                break
            if (local_rc is not None and local_rc != 0) or (remote_rc is not None and remote_rc != 0):
                break
            if time.time() >= deadline:
                timed_out = True
                break
            time.sleep(5)
    finally:
        if timed_out or (local_rc is not None and local_rc != 0) or (remote_rc is not None and remote_rc != 0):
            terminate_local_proc(local_proc)
            cleanup_remote(args.remote_host, args.master_port)
        else:
            terminate_local_proc(local_proc)
        if remote_proc.poll() is None:
            remote_proc.terminate()
            try:
                remote_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                remote_proc.kill()
                remote_proc.wait(timeout=10)
        if local_proc is not None and local_rc is None:
            local_rc = local_proc.poll()
        if remote_rc is None:
            remote_rc = remote_proc.poll()

    payload = {
        'batch_size': args.batch_size,
        'micro_batch_size': args.micro_batch_size,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'schedule_mode': args.schedule_mode,
        'local_returncode': local_rc,
        'remote_returncode': remote_rc,
        'local_log': str(local_log),
        'remote_log': f'{args.remote_host}:{remote_log}',
        'remote_result': f'{args.remote_host}:{remote_result}',
        'timed_out': timed_out,
        'success': (not timed_out) and local_rc == 0 and remote_rc == 0,
    }
    if payload['success']:
        payload['result'] = json.loads(ssh_text(args.remote_host, f'cat {remote_result}'))

    local_report.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == '__main__':
    main()
