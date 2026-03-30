#!/usr/bin/env python3
import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict

import safetensors.torch
import torch
from transformers import PaliGemmaConfig
from transformers.models.gemma.configuration_gemma import GemmaConfig as GemmaTextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig


def _get_ms_swift_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _get_workspace_root() -> Path:
    return _get_ms_swift_root().parent


def _get_openpi_root() -> Path:
    return _get_workspace_root() / 'openpi'


sys.path.insert(0, str(_get_openpi_root()))

import openpi.models.gemma as openpi_gemma


DEFAULT_TOKENIZER_MODEL = Path('/home/smap/.cache/openpi/big_vision/paligemma_tokenizer.model')
IMAGE_KEYS = ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
DTYPE_MAP = {
    'float32': torch.float32,
    'bfloat16': torch.bfloat16,
}


def _load_openpi_converter_module():
    module_path = _get_openpi_root() / 'examples' / 'convert_jax_model_to_pytorch.py'
    spec = importlib.util.spec_from_file_location('openpi_convert_jax_model_to_pytorch', module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Failed to load converter helpers from: {module_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_paligemma_config_dict() -> Dict:
    text_variant = openpi_gemma.get_config('gemma_2b')
    text_config = GemmaTextConfig(
        vocab_size=257152,
        hidden_size=text_variant.width,
        intermediate_size=text_variant.mlp_dim,
        num_hidden_layers=text_variant.depth,
        num_attention_heads=text_variant.num_heads,
        num_key_value_heads=text_variant.num_kv_heads,
        head_dim=text_variant.head_dim,
        hidden_act='gelu_pytorch_tanh',
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
    )
    vision_config = SiglipVisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=224,
        patch_size=14,
        num_channels=3,
    )
    paligemma_config = PaliGemmaConfig(
        text_config=text_config.to_dict(),
        vision_config=vision_config.to_dict(),
        projection_dim=text_variant.width,
        image_token_index=257152,
        vocab_size=257152,
    ).to_dict()
    paligemma_config['text_config']['hidden_act'] = 'gelu_pytorch_tanh'
    paligemma_config['text_config']['hidden_activation'] = 'gelu_pytorch_tanh'
    return paligemma_config


def _build_vla_config_dict(dtype: str) -> Dict:
    expert_variant = openpi_gemma.get_config('gemma_300m')
    return {
        'model_type': 'vla',
        'architectures': ['Pi0VLAForActionPrediction'],
        'paligemma_config': _build_paligemma_config_dict(),
        'paligemma_model_name_or_path': None,
        'action_dim': 32,
        'action_horizon': 50,
        'state_dim': 32,
        'num_images': 3,
        'max_token_len': 48,
        'action_expert_hidden_size': expert_variant.width,
        'action_expert_intermediate_size': expert_variant.mlp_dim,
        'action_expert_num_hidden_layers': expert_variant.depth,
        'action_expert_num_attention_heads': expert_variant.num_heads,
        'action_expert_num_key_value_heads': expert_variant.num_kv_heads,
        'action_expert_head_dim': expert_variant.head_dim,
        'image_keys': IMAGE_KEYS,
        'tokenizer_model_path': 'paligemma_tokenizer.model',
        'pad_token_id': 0,
        'bos_token_id': 2,
        'eos_token_id': 1,
        'torch_dtype': dtype,
    }


def _convert_projection_params(initial_params: Dict) -> Dict[str, torch.Tensor]:
    projection_params = {}
    for key in ['state_proj', 'action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out']:
        kernel = initial_params['projection_params'][key]['kernel']
        bias = initial_params['projection_params'][key]['bias']
        if isinstance(kernel, dict):
            kernel = kernel['value']
            bias = bias['value']
        projection_params[f'{key}.weight'] = torch.from_numpy(kernel).T
        projection_params[f'{key}.bias'] = torch.from_numpy(bias)
    return projection_params


def _rename_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    renamed = {}
    for key, value in state_dict.items():
        if key.startswith('paligemma_with_expert.paligemma.'):
            new_key = key.replace('paligemma_with_expert.paligemma.', 'paligemma.', 1)
        elif key.startswith('paligemma_with_expert.gemma_expert.model.'):
            new_key = key.replace('paligemma_with_expert.gemma_expert.model.', 'action_expert.', 1)
        else:
            new_key = key
        renamed[new_key] = value
    return renamed


def _cast_state_dict_dtype(state_dict: Dict[str, torch.Tensor], dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    return {key: value.to(dtype=dtype) if torch.is_floating_point(value) else value for key, value in state_dict.items()}


def _copy_tokenizer_model(output_dir: Path, tokenizer_model_path: Path) -> None:
    destination = output_dir / 'paligemma_tokenizer.model'
    if destination.resolve() == tokenizer_model_path.resolve():
        return
    shutil.copy2(tokenizer_model_path, destination)


def convert_openpi_orbax_to_vla(checkpoint_dir: Path, output_dir: Path, *, dtype: str,
                                tokenizer_model_path: Path) -> None:
    if not (checkpoint_dir / 'params' / '_METADATA').is_file():
        raise FileNotFoundError(f'Not an openpi orbax checkpoint: {checkpoint_dir}')
    if not tokenizer_model_path.is_file():
        raise FileNotFoundError(f'Tokenizer model not found: {tokenizer_model_path}')

    print(f'[1/5] restoring orbax checkpoint from {checkpoint_dir}', flush=True)
    converter_module = _load_openpi_converter_module()
    initial_params = converter_module.slice_initial_orbax_checkpoint(str(checkpoint_dir), restore_precision=dtype)
    print('[2/5] converting projection and paligemma weights', flush=True)
    projection_state = _convert_projection_params(initial_params)

    paligemma_config = PaliGemmaConfig.from_dict(_build_paligemma_config_dict())
    paligemma_state, expert_state = converter_module.slice_paligemma_state_dict(
        dict(initial_params['paligemma_params']), paligemma_config)
    print('[3/5] converting action expert weights', flush=True)
    gemma_state = converter_module.slice_gemma_state_dict(
        dict(expert_state),
        openpi_gemma.get_config('gemma_300m'),
        num_expert=1,
        checkpoint_dir=str(checkpoint_dir),
        pi05=False,
    )

    merged_state = {}
    merged_state.update(_rename_state_dict_keys(paligemma_state))
    merged_state.update(_rename_state_dict_keys(gemma_state))
    merged_state.update(projection_state)
    merged_state['paligemma.lm_head.weight'] = merged_state['paligemma.model.language_model.embed_tokens.weight'].clone()
    merged_state = _cast_state_dict_dtype(merged_state, DTYPE_MAP[dtype])

    print(f'[4/5] writing converted checkpoint to {output_dir}', flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(merged_state, output_dir / 'model.safetensors')
    _copy_tokenizer_model(output_dir, tokenizer_model_path)
    with open(output_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(_build_vla_config_dict(dtype), f, indent=2)
    print('[5/5] conversion finished', flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--dtype', choices=sorted(DTYPE_MAP.keys()), default='bfloat16')
    parser.add_argument('--tokenizer-model-path', default=str(DEFAULT_TOKENIZER_MODEL))
    return parser.parse_args()


def main():
    args = parse_args()
    convert_openpi_orbax_to_vla(
        Path(args.checkpoint_dir).expanduser().resolve(),
        Path(args.output_dir).expanduser().resolve(),
        dtype=args.dtype,
        tokenizer_model_path=Path(args.tokenizer_model_path).expanduser().resolve(),
    )


if __name__ == '__main__':
    main()
