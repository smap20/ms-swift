#!/usr/bin/env python3
import argparse
import copy
import json
import os
import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import PretrainedConfig

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from swift.megatron.arguments import MegatronArguments
from swift.megatron.model import get_mcore_model
from swift.model import get_model_processor
from swift.model.models.vla import VLAConfig


class _TensorLoader:

    def __init__(self, tensor):
        self.tensor = tensor

    def load(self):
        return self.tensor


def _build_qwen_prompt(processor, num_images: int, prompt: str) -> str:
    image_token = getattr(processor, 'image_token', '<|image_pad|>')
    vision_start_token = getattr(processor, 'vision_start_token', '<|vision_start|>')
    vision_end_token = getattr(processor, 'vision_end_token', '<|vision_end|>')
    return '\n'.join([f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)] + [prompt])


def _stats(diff: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = diff.detach().float().reshape(-1)
    ref = ref.detach().float().reshape(-1).abs()
    rel = diff / torch.clamp(ref, min=1e-8)
    out = {
        'mean_abs': float(diff.mean().item()),
        'p95_abs': float(diff.quantile(0.95).item()),
        'p99_abs': float(diff.quantile(0.99).item()),
        'max_abs': float(diff.max().item()),
        'raw_max_rel': float(rel.max().item()),
    }
    for thr in (1e-3, 1e-2, 1e-1, 1.0):
        mask = ref >= thr
        out[f'max_rel_ref_ge_{thr}'] = float(rel[mask].max().item()) if mask.any() else None
    return out


def _save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.detach().cpu().float(), path)


def _max_entry(diff: torch.Tensor, ref: torch.Tensor) -> dict:
    diff = diff.detach().float()
    ref = ref.detach().float()
    idx = diff.abs().reshape(-1).argmax().item()
    unraveled = list(torch.unravel_index(torch.tensor(idx), diff.shape))
    return {
        'index': [int(x) for x in unraveled],
        'abs_diff': float(diff.reshape(-1)[idx].abs().item()),
        'ref_value': float(ref.reshape(-1)[idx].item()),
    }


def main():
    parser = argparse.ArgumentParser(description='Dump layer-0 fused-QKV vs separate-QKV parity tensors.')
    parser.add_argument('--model-dir', default='/mnt/starvla_workspace/checkpoints/Qwen3-VL-4B-Instruct')
    parser.add_argument('--output-root', default='artifacts/qwen3_vla_parity')
    parser.add_argument('--label', default='layer0_qkv')
    parser.add_argument('--prompt', default='pick up the blue block')
    parser.add_argument('--num-images', type=int, default=3)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model_dir = str(Path(args.model_dir).resolve())
    output_root = Path(args.output_root).resolve()
    save_dir = output_root / f'{args.label}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    save_dir.mkdir(parents=True, exist_ok=True)

    config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
    hf_config = VLAConfig.from_base_model_config_dict(copy.deepcopy(config_dict), base_model_name_or_path=model_dir)

    hf_model, processor = get_model_processor(
        model_dir,
        model_type='vla',
        torch_dtype=torch.bfloat16,
        device_map='cuda:0',
    )
    hf_model.eval()

    images = [Image.new('RGB', (args.image_size, args.image_size), color=(i * 30, i * 20, i * 10))
              for i in range(args.num_images)]
    inputs = processor(
        images=images,
        text=[_build_qwen_prompt(processor, len(images), args.prompt)],
        return_tensors='pt',
    )
    device = next(hf_model.parameters()).device
    feed = {
        'input_ids': inputs['input_ids'].to(device),
        'attention_mask': inputs['attention_mask'].to(device),
        'pixel_values': inputs['pixel_values'].to(device=device, dtype=next(hf_model.parameters()).dtype),
        'image_grid_thw': inputs['image_grid_thw'].to(device),
        'token_type_ids': inputs.get('mm_token_type_ids'),
    }
    if feed['token_type_ids'] is not None:
        feed['token_type_ids'] = feed['token_type_ids'].to(device)
    else:
        del feed['token_type_ids']

    args_mg = MegatronArguments(
        model=model_dir,
        model_type='vla',
        torch_dtype=torch.bfloat16,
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
    )
    mg_model = get_mcore_model(args_mg, hf_config)[0]
    mg_model.eval()

    bridge = args_mg.megatron_model_meta.bridge_cls(args_mg)
    bridge.config = mg_model.config
    bridge._disable_tqdm = True
    state_dict = {k: _TensorLoader(v) for k, v in hf_model.state_dict().items()}
    list(bridge._convert([mg_model], state_dict, '', True, 'Loading: '))
    del state_dict
    mg_model.to(device='cuda:0', dtype=torch.bfloat16)

    hf_prefix = hf_model._prepare_qwen_prefix(
        feed['input_ids'],
        feed['attention_mask'],
        feed['pixel_values'],
        feed['image_grid_thw'],
        feed.get('token_type_ids'),
    )
    mg_position_ids, _ = mg_model._compute_qwen_position_ids(
        feed['input_ids'],
        feed['image_grid_thw'],
        feed['attention_mask'].to(dtype=torch.bool),
        feed.get('token_type_ids'),
    )
    mg_prefix_embs, _ = mg_model._embed_prefix(
        feed['input_ids'],
        mg_position_ids,
        feed['pixel_values'],
        feed['image_grid_thw'],
    )
    mg_prefix_embs = mg_prefix_embs.transpose(0, 1).contiguous()

    hf_layer0 = hf_model.vlm_language_model.layers[0]
    mg_layer0 = mg_model.language_model.decoder.layers[0]
    mg_norm = mg_layer0.input_layernorm(mg_prefix_embs.transpose(0, 1).contiguous())
    hf_norm = hf_layer0.input_layernorm(hf_prefix['inputs_embeds'])

    with torch.no_grad():
        mixed_qkv, _ = mg_layer0.self_attention.linear_qkv(mg_norm)
        mixed_qkv = mixed_qkv.transpose(0, 1).contiguous()

        hf_q_raw = hf_layer0.self_attn.q_proj(hf_norm)
        hf_k_raw = hf_layer0.self_attn.k_proj(hf_norm)
        hf_v_raw = hf_layer0.self_attn.v_proj(hf_norm)

        num_query_groups = mg_model.config.num_query_groups
        q_dim = hf_q_raw.shape[-1] // num_query_groups
        k_dim = hf_k_raw.shape[-1] // num_query_groups
        v_dim = hf_v_raw.shape[-1] // num_query_groups

        mg_shaped = mixed_qkv.view(mixed_qkv.shape[0], mixed_qkv.shape[1], num_query_groups, q_dim + k_dim + v_dim)
        mg_q_raw = mg_shaped[..., :q_dim].reshape_as(hf_q_raw)
        mg_k_raw = mg_shaped[..., q_dim:q_dim + k_dim].reshape_as(hf_k_raw)
        mg_v_raw = mg_shaped[..., q_dim + k_dim:].reshape_as(hf_v_raw)

        packed_weight = mg_layer0.self_attention.linear_qkv.weight.view(num_query_groups, q_dim + k_dim + v_dim, -1)
        q_weight = packed_weight[:, :q_dim, :].reshape(-1, packed_weight.shape[-1]).contiguous()
        k_weight = packed_weight[:, q_dim:q_dim + k_dim, :].reshape(-1, packed_weight.shape[-1]).contiguous()
        v_weight = packed_weight[:, q_dim + k_dim:, :].reshape(-1, packed_weight.shape[-1]).contiguous()

        q_bias = k_bias = v_bias = None
        if getattr(mg_layer0.self_attention.linear_qkv, 'bias', None) is not None:
            packed_bias = mg_layer0.self_attention.linear_qkv.bias.view(num_query_groups, q_dim + k_dim + v_dim)
            q_bias = packed_bias[:, :q_dim].reshape(-1).contiguous()
            k_bias = packed_bias[:, q_dim:q_dim + k_dim].reshape(-1).contiguous()
            v_bias = packed_bias[:, q_dim + k_dim:].reshape(-1).contiguous()

        manual_q_raw = F.linear(mg_norm.transpose(0, 1).contiguous(), q_weight, q_bias)
        manual_k_raw = F.linear(mg_norm.transpose(0, 1).contiguous(), k_weight, k_bias)
        manual_v_raw = F.linear(mg_norm.transpose(0, 1).contiguous(), v_weight, v_bias)

        hf_hidden_shape = (*hf_norm.shape[:-1], -1, hf_layer0.self_attn.head_dim)
        hf_q = hf_layer0.self_attn.q_norm(hf_q_raw.view(hf_hidden_shape)).transpose(1, 2).contiguous()
        hf_k = hf_layer0.self_attn.k_norm(hf_k_raw.view(hf_hidden_shape)).transpose(1, 2).contiguous()
        hf_v = hf_v_raw.view(hf_hidden_shape).transpose(1, 2).contiguous()

        mg_q = mg_layer0.self_attention.q_layernorm(
            mg_q_raw.view(mg_q_raw.shape[0], mg_q_raw.shape[1], mg_model.config.num_attention_heads, -1)
        ).transpose(1, 2).contiguous()
        mg_k = mg_layer0.self_attention.k_layernorm(
            mg_k_raw.view(mg_k_raw.shape[0], mg_k_raw.shape[1], mg_model.config.num_query_groups, -1)
        ).transpose(1, 2).contiguous()
        mg_v = mg_v_raw.view(mg_v_raw.shape[0], mg_v_raw.shape[1], mg_model.config.num_query_groups, -1).transpose(
            1, 2).contiguous()

        manual_q = mg_layer0.self_attention.q_layernorm(
            manual_q_raw.view(manual_q_raw.shape[0], manual_q_raw.shape[1], mg_model.config.num_attention_heads, -1)
        ).transpose(1, 2).contiguous()
        manual_k = mg_layer0.self_attention.k_layernorm(
            manual_k_raw.view(manual_k_raw.shape[0], manual_k_raw.shape[1], mg_model.config.num_query_groups, -1)
        ).transpose(1, 2).contiguous()
        manual_v = manual_v_raw.view(
            manual_v_raw.shape[0], manual_v_raw.shape[1], mg_model.config.num_query_groups, -1).transpose(
                1, 2).contiguous()

    tensors = {
        'hf_q_raw': hf_q_raw,
        'hf_k_raw': hf_k_raw,
        'hf_v_raw': hf_v_raw,
        'mg_fused_q_raw': mg_q_raw,
        'mg_fused_k_raw': mg_k_raw,
        'mg_fused_v_raw': mg_v_raw,
        'mg_manual_q_raw': manual_q_raw,
        'mg_manual_k_raw': manual_k_raw,
        'mg_manual_v_raw': manual_v_raw,
        'hf_q': hf_q,
        'hf_k': hf_k,
        'hf_v': hf_v,
        'mg_fused_q': mg_q,
        'mg_fused_k': mg_k,
        'mg_fused_v': mg_v,
        'mg_manual_q': manual_q,
        'mg_manual_k': manual_k,
        'mg_manual_v': manual_v,
    }
    for name, tensor in tensors.items():
        _save_tensor(save_dir / f'{name}.pt', tensor)

    report = {
        'label': args.label,
        'save_dir': str(save_dir),
        'layer0_input_layernorm_max_abs': float((mg_norm.transpose(0, 1) - hf_norm).abs().max().item()),
        'comparisons': {
            'raw_q_fused_vs_hf': _stats((mg_q_raw - hf_q_raw).abs(), hf_q_raw),
            'raw_k_fused_vs_hf': _stats((mg_k_raw - hf_k_raw).abs(), hf_k_raw),
            'raw_v_fused_vs_hf': _stats((mg_v_raw - hf_v_raw).abs(), hf_v_raw),
            'raw_q_manual_vs_hf': _stats((manual_q_raw - hf_q_raw).abs(), hf_q_raw),
            'raw_k_manual_vs_hf': _stats((manual_k_raw - hf_k_raw).abs(), hf_k_raw),
            'raw_v_manual_vs_hf': _stats((manual_v_raw - hf_v_raw).abs(), hf_v_raw),
            'raw_q_fused_vs_manual': _stats((mg_q_raw - manual_q_raw).abs(), manual_q_raw),
            'raw_k_fused_vs_manual': _stats((mg_k_raw - manual_k_raw).abs(), manual_k_raw),
            'raw_v_fused_vs_manual': _stats((mg_v_raw - manual_v_raw).abs(), manual_v_raw),
            'post_q_fused_vs_hf': _stats((mg_q - hf_q).abs(), hf_q),
            'post_k_fused_vs_hf': _stats((mg_k - hf_k).abs(), hf_k),
            'post_v_fused_vs_hf': _stats((mg_v - hf_v).abs(), hf_v),
            'post_q_manual_vs_hf': _stats((manual_q - hf_q).abs(), hf_q),
            'post_k_manual_vs_hf': _stats((manual_k - hf_k).abs(), hf_k),
            'post_v_manual_vs_hf': _stats((manual_v - hf_v).abs(), hf_v),
        },
        'max_entries': {
            'raw_k_fused_vs_hf': _max_entry(mg_k_raw - hf_k_raw, hf_k_raw),
            'raw_k_fused_vs_manual': _max_entry(mg_k_raw - manual_k_raw, manual_k_raw),
            'post_k_fused_vs_hf': _max_entry(mg_k - hf_k, hf_k),
            'post_k_fused_vs_manual': _max_entry(mg_k - manual_k, manual_k),
        },
    }
    (save_dir / 'metadata.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
