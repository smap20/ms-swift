#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path
from typing import Dict

import safetensors.torch
import torch
from transformers import PaliGemmaConfig
from transformers.models.gemma.configuration_gemma import GemmaConfig as GemmaTextConfig
from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

DEFAULT_TOKENIZER_MODEL = Path('/home/smap/.cache/openpi/big_vision/paligemma_tokenizer.model')
IMAGE_KEYS = ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
DTYPE_MAP = {
    'float32': torch.float32,
    'bfloat16': torch.bfloat16,
}
VARIANT_CONFIGS = {
    'gemma_2b': {
        'width': 2048,
        'depth': 18,
        'mlp_dim': 16384,
        'num_heads': 8,
        'num_kv_heads': 1,
        'head_dim': 256,
    },
    'gemma_300m': {
        'width': 1024,
        'depth': 18,
        'mlp_dim': 4096,
        'num_heads': 8,
        'num_kv_heads': 1,
        'head_dim': 256,
    },
}


def _resolve_variant(variant: str) -> Dict[str, int]:
    if variant in VARIANT_CONFIGS:
        return VARIANT_CONFIGS[variant]
    if variant.endswith('_lora'):
        base_variant = variant[:-5]
        if base_variant in VARIANT_CONFIGS:
            return VARIANT_CONFIGS[base_variant]
    raise ValueError(f'Unsupported OpenPI Gemma variant: {variant}')


def _build_paligemma_config_dict(variant: str) -> Dict:
    text_variant = _resolve_variant(variant)
    text_config = GemmaTextConfig(
        vocab_size=257152,
        hidden_size=text_variant['width'],
        intermediate_size=text_variant['mlp_dim'],
        num_hidden_layers=text_variant['depth'],
        num_attention_heads=text_variant['num_heads'],
        num_key_value_heads=text_variant['num_kv_heads'],
        head_dim=text_variant['head_dim'],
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
        projection_dim=text_variant['width'],
        image_token_index=257152,
        vocab_size=257152,
    ).to_dict()
    paligemma_config['text_config']['hidden_act'] = 'gelu_pytorch_tanh'
    paligemma_config['text_config']['hidden_activation'] = 'gelu_pytorch_tanh'
    return paligemma_config


def _build_vla_config_dict(
    *,
    dtype: str,
    action_dim: int,
    action_horizon: int,
    pi05: bool,
    paligemma_variant: str,
    action_expert_variant: str,
) -> Dict:
    expert_variant = _resolve_variant(action_expert_variant)
    return {
        'model_type': 'vla',
        'architectures': ['Pi0VLAForActionPrediction'],
        'paligemma_config': _build_paligemma_config_dict(paligemma_variant),
        'paligemma_model_name_or_path': None,
        'action_dim': action_dim,
        'action_horizon': action_horizon,
        'state_dim': action_dim,
        'pi05': pi05,
        'num_images': 3,
        'max_token_len': 200 if pi05 else 48,
        'action_expert_hidden_size': expert_variant['width'],
        'action_expert_intermediate_size': expert_variant['mlp_dim'],
        'action_expert_num_hidden_layers': expert_variant['depth'],
        'action_expert_num_attention_heads': expert_variant['num_heads'],
        'action_expert_num_key_value_heads': expert_variant['num_kv_heads'],
        'action_expert_head_dim': expert_variant['head_dim'],
        'image_keys': IMAGE_KEYS,
        'tokenizer_model_path': 'paligemma_tokenizer.model',
        'pad_token_id': 0,
        'bos_token_id': 2,
        'eos_token_id': 1,
        'torch_dtype': dtype,
    }


def _rename_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    renamed = {}
    for key, value in state_dict.items():
        if key.startswith('paligemma_with_expert.paligemma.'):
            new_key = key.replace('paligemma_with_expert.paligemma.', 'paligemma.', 1)
        elif key.startswith('paligemma_with_expert.gemma_expert.model.'):
            new_key = key.replace('paligemma_with_expert.gemma_expert.model.', 'action_expert.', 1)
        elif key == 'paligemma_with_expert.gemma_expert.lm_head.weight':
            continue
        else:
            new_key = key
        renamed[new_key] = value
    if 'paligemma.lm_head.weight' not in renamed and 'paligemma.model.language_model.embed_tokens.weight' in renamed:
        renamed['paligemma.lm_head.weight'] = renamed['paligemma.model.language_model.embed_tokens.weight'].clone()
    if 'paligemma.model.language_model.embed_tokens.weight' not in renamed and 'paligemma.lm_head.weight' in renamed:
        renamed['paligemma.model.language_model.embed_tokens.weight'] = renamed['paligemma.lm_head.weight'].clone()
    return renamed


def _cast_state_dict_dtype(state_dict: Dict[str, torch.Tensor], dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    return {key: value.to(dtype=dtype) if torch.is_floating_point(value) else value for key, value in state_dict.items()}


def _copy_tokenizer_model(output_dir: Path, tokenizer_model_path: Path) -> None:
    destination = output_dir / 'paligemma_tokenizer.model'
    if destination.resolve() == tokenizer_model_path.resolve():
        return
    shutil.copy2(tokenizer_model_path, destination)


def _detect_pi05(state_dict: Dict[str, torch.Tensor]) -> bool:
    return 'time_mlp_in.weight' in state_dict or any('.input_layernorm.dense.weight' in key for key in state_dict)


def convert_openpi_pytorch_to_vla(input_dir: Path, output_dir: Path, *, dtype: str, tokenizer_model_path: Path) -> None:
    config_path = input_dir / 'config.json'
    weights_path = input_dir / 'model.safetensors'
    if not config_path.is_file():
        raise FileNotFoundError(f'Config not found: {config_path}')
    if not weights_path.is_file():
        raise FileNotFoundError(f'Weights not found: {weights_path}')
    if not tokenizer_model_path.is_file():
        raise FileNotFoundError(f'Tokenizer model not found: {tokenizer_model_path}')

    input_config = json.loads(config_path.read_text())
    source_state = safetensors.torch.load_file(weights_path)
    pi05 = _detect_pi05(source_state)
    target_state = _cast_state_dict_dtype(_rename_state_dict_keys(source_state), DTYPE_MAP[dtype])

    action_dim = int(input_config.get('action_dim', 32))
    action_horizon = int(input_config.get('action_horizon', 50))
    paligemma_variant = input_config.get('paligemma_variant', 'gemma_2b')
    action_expert_variant = input_config.get('action_expert_variant', 'gemma_300m')

    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(target_state, output_dir / 'model.safetensors')
    _copy_tokenizer_model(output_dir, tokenizer_model_path)
    with open(output_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(
            _build_vla_config_dict(
                dtype=dtype,
                action_dim=action_dim,
                action_horizon=action_horizon,
                pi05=pi05,
                paligemma_variant=paligemma_variant,
                action_expert_variant=action_expert_variant,
            ),
            f,
            indent=2,
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--dtype', choices=sorted(DTYPE_MAP.keys()), default='bfloat16')
    parser.add_argument('--tokenizer-model-path', default=str(DEFAULT_TOKENIZER_MODEL))
    return parser.parse_args()


def main():
    args = parse_args()
    convert_openpi_pytorch_to_vla(
        Path(args.input_dir).expanduser().resolve(),
        Path(args.output_dir).expanduser().resolve(),
        dtype=args.dtype,
        tokenizer_model_path=Path(args.tokenizer_model_path).expanduser().resolve(),
    )


if __name__ == '__main__':
    main()
