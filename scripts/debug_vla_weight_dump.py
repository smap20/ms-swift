#!/usr/bin/env python3
import argparse
import copy
import json
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import PretrainedConfig


def _tensor_stats(tensor: torch.Tensor) -> dict:
    tensor = tensor.float()
    return {
        'shape': list(tensor.shape),
        'mean': float(tensor.mean().item()),
        'std': float(tensor.std().item()),
        'min': float(tensor.min().item()),
        'max': float(tensor.max().item()),
        'l2': float(torch.linalg.vector_norm(tensor.reshape(-1)).item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=1)
    parser.add_argument('--torch-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--save-head-tensors', action='store_true')
    args = parser.parse_args()

    from swift.megatron.arguments import MegatronArguments
    from swift.megatron.model import get_mcore_model
    from swift.model.models.vla import VLAConfig

    dtype = {'bfloat16': torch.bfloat16, 'float32': torch.float32}[args.torch_dtype]
    model_dir = str(args.model_dir.expanduser().resolve())
    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)
    mg_args = MegatronArguments(
        model=model_dir,
        model_type='vla',
        torch_dtype=dtype,
        attention_backend='local',
        padding_free=False,
        use_cpu_initialization=False,
        no_save_optim=True,
        no_save_rng=True,
        no_load_optim=True,
        no_load_rng=True,
        finetune=True,
        micro_batch_size=1,
        global_batch_size=1,
        tensor_model_parallel_size=args.tp_size,
        pipeline_model_parallel_size=args.pp_size,
        context_parallel_size=1,
        sequence_parallel=False,
    )
    mg_model = get_mcore_model(mg_args, hf_config)[0]
    bridge = mg_args.megatron_model_meta.bridge_cls(mg_args)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    bridge.load_weights([mg_model], model_dir)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank()

    data = {
        'rank': rank,
        'tp_size': args.tp_size,
        'pp_size': args.pp_size,
        'language': {},
        'action_expert': {},
        'heads': {
            'action_in_proj_weight': _tensor_stats(mg_model.action_in_proj.weight),
            'action_in_proj_bias': _tensor_stats(mg_model.action_in_proj.bias),
            'action_out_proj_weight': _tensor_stats(mg_model.action_out_proj.weight),
            'action_out_proj_bias': _tensor_stats(mg_model.action_out_proj.bias),
            'state_proj_weight': _tensor_stats(mg_model.state_proj.weight),
            'state_proj_bias': _tensor_stats(mg_model.state_proj.bias),
            'action_time_mlp_in_weight': _tensor_stats(mg_model.action_time_mlp_in.weight),
            'action_time_mlp_in_bias': _tensor_stats(mg_model.action_time_mlp_in.bias),
            'action_time_mlp_out_weight': _tensor_stats(mg_model.action_time_mlp_out.weight),
            'action_time_mlp_out_bias': _tensor_stats(mg_model.action_time_mlp_out.bias),
        },
    }

    for name, decoder in [('language', mg_model.language_model.decoder), ('action_expert', mg_model.action_expert.decoder)]:
        for layer in decoder.layers:
            layer_idx = layer.layer_number - 1
            data[name][str(layer_idx)] = {
                'input_layernorm': _tensor_stats(layer.input_layernorm.weight),
                'pre_mlp_layernorm': _tensor_stats(layer.pre_mlp_layernorm.weight),
                'linear_qkv': _tensor_stats(layer.self_attention.linear_qkv.weight),
                'linear_proj': _tensor_stats(layer.self_attention.linear_proj.weight),
                'linear_fc1': _tensor_stats(layer.mlp.linear_fc1.weight),
                'linear_fc2': _tensor_stats(layer.mlp.linear_fc2.weight),
            }
    path = output_dir / f'rank{rank}.json'
    path.write_text(json.dumps(data, indent=2))
    if args.save_head_tensors:
        torch.save(mg_model.action_out_proj.weight.detach().cpu(), output_dir / f'rank{rank}_action_out_proj_weight.pt')
        torch.save(mg_model.action_out_proj.bias.detach().cpu(), output_dir / f'rank{rank}_action_out_proj_bias.pt')
    dist.barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
