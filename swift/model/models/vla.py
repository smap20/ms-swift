# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import inspect
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import (AutoConfig, AutoProcessor, GemmaConfig, GemmaModel, PaliGemmaConfig,
                          PaliGemmaForConditionalGeneration, PreTrainedModel, PretrainedConfig)
from transformers import SiglipImageProcessor
from transformers.models.gemma import modeling_gemma
from transformers.utils import ModelOutput

from swift.template import TemplateType
from swift.utils import Processor, get_logger
from ..constant import MLLMModelType
from ..model_meta import ModelMeta
from ..register import ModelLoader, register_model

logger = get_logger()


@dataclass
class VLAOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    action_flows: Optional[torch.FloatTensor] = None
    flow_targets: Optional[torch.FloatTensor] = None
    actions: Optional[torch.FloatTensor] = None
    noisy_actions: Optional[torch.FloatTensor] = None


class VLAConfig(PretrainedConfig):
    model_type = 'vla'
    action_route_modes = {'expert', 'shared_backbone_mlp'}

    def __init__(
        self,
        *,
        base_model_type: Optional[str] = None,
        base_model_config: Optional[Dict[str, Any]] = None,
        base_model_name_or_path: Optional[str] = None,
        paligemma_config: Optional[Dict[str, Any]] = None,
        paligemma_model_name_or_path: Optional[str] = None,
        action_dim: int = 32,
        action_horizon: int = 50,
        state_dim: Optional[int] = None,
        pi05: bool = False,
        num_images: int = 3,
        max_token_len: int = 48,
        vlm_attention_mode: str = 'bidirectional',
        action_route_mode: str = 'expert',
        action_expert_hidden_size: Optional[int] = None,
        action_expert_intermediate_size: Optional[int] = None,
        action_expert_num_hidden_layers: Optional[int] = None,
        action_expert_num_attention_heads: Optional[int] = None,
        action_expert_num_key_value_heads: Optional[int] = None,
        action_expert_head_dim: Optional[int] = None,
        image_keys: Optional[List[str]] = None,
        tokenizer_model_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        if paligemma_config is None:
            paligemma_config = {}
        if base_model_config is None:
            base_model_config = copy.deepcopy(paligemma_config)
        if base_model_name_or_path is None:
            base_model_name_or_path = paligemma_model_name_or_path
        if base_model_type is None:
            base_model_type = (base_model_config or {}).get('model_type') or ('paligemma' if paligemma_config else None)
        if base_model_type is None:
            raise ValueError('`base_model_type` could not be inferred for VLAConfig.')
        if vlm_attention_mode not in {'bidirectional', 'causal'}:
            raise ValueError(
                f'Unsupported `vlm_attention_mode`: {vlm_attention_mode}. Expected one of '
                "['bidirectional', 'causal'].")
        if action_route_mode not in self.action_route_modes:
            raise ValueError(
                f'Unsupported `action_route_mode`: {action_route_mode}. Expected one of '
                f'{sorted(self.action_route_modes)}.')

        self.base_model_type = base_model_type
        self.base_model_config = base_model_config
        self.base_model_name_or_path = base_model_name_or_path
        self.paligemma_config = paligemma_config
        self.paligemma_model_name_or_path = paligemma_model_name_or_path
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.state_dim = state_dim or action_dim
        self.pi05 = pi05
        self.num_images = num_images
        self.max_token_len = max_token_len
        self.vlm_attention_mode = vlm_attention_mode
        self.action_route_mode = action_route_mode
        self.action_expert_hidden_size = action_expert_hidden_size
        self.action_expert_intermediate_size = action_expert_intermediate_size
        self.action_expert_num_hidden_layers = action_expert_num_hidden_layers
        self.action_expert_num_attention_heads = action_expert_num_attention_heads
        self.action_expert_num_key_value_heads = action_expert_num_key_value_heads
        self.action_expert_head_dim = action_expert_head_dim
        self.image_keys = image_keys or ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
        self.tokenizer_model_path = tokenizer_model_path
        if self.base_model_type == 'paligemma':
            self.paligemma_config = copy.deepcopy(self.base_model_config)
            self.paligemma_model_name_or_path = self.base_model_name_or_path
        super().__init__(**kwargs)

    @classmethod
    def from_base_model_config(
        cls,
        base_config: PretrainedConfig,
        *,
        base_model_name_or_path: Optional[str] = None,
        action_dim: int = 32,
        action_horizon: int = 50,
        state_dim: Optional[int] = None,
        pi05: bool = False,
        max_token_len: int = 48,
        num_images: int = 3,
        vlm_attention_mode: str = 'bidirectional',
        action_route_mode: str = 'expert',
        action_expert_hidden_size: Optional[int] = None,
        action_expert_intermediate_size: Optional[int] = None,
        action_expert_num_hidden_layers: Optional[int] = None,
        action_expert_num_attention_heads: Optional[int] = None,
        action_expert_num_key_value_heads: Optional[int] = None,
        action_expert_head_dim: Optional[int] = None,
        tokenizer_model_path: Optional[str] = None,
    ) -> 'VLAConfig':
        text_config = base_config.text_config
        hidden_size = text_config.hidden_size
        head_dim = getattr(text_config, 'head_dim', hidden_size // text_config.num_attention_heads)
        expert_hidden = action_expert_hidden_size or hidden_size
        expert_num_heads = action_expert_num_attention_heads or text_config.num_attention_heads
        expert_head_dim = action_expert_head_dim or head_dim
        return cls(
            base_model_type=getattr(base_config, 'model_type', None),
            base_model_config=base_config.to_dict(),
            base_model_name_or_path=base_model_name_or_path,
            paligemma_config=base_config.to_dict() if getattr(base_config, 'model_type', None) == 'paligemma' else None,
            paligemma_model_name_or_path=base_model_name_or_path if getattr(base_config, 'model_type', None) == 'paligemma' else None,
            action_dim=action_dim,
            action_horizon=action_horizon,
            state_dim=state_dim or action_dim,
            pi05=pi05,
            max_token_len=max_token_len,
            num_images=num_images,
            vlm_attention_mode=vlm_attention_mode,
            action_route_mode=action_route_mode,
            action_expert_hidden_size=expert_hidden,
            action_expert_intermediate_size=action_expert_intermediate_size or text_config.intermediate_size,
            action_expert_num_hidden_layers=action_expert_num_hidden_layers or text_config.num_hidden_layers,
            action_expert_num_attention_heads=expert_num_heads,
            action_expert_num_key_value_heads=action_expert_num_key_value_heads or text_config.num_key_value_heads,
            action_expert_head_dim=expert_head_dim,
            tokenizer_model_path=tokenizer_model_path,
            pad_token_id=text_config.pad_token_id,
            bos_token_id=text_config.bos_token_id,
            eos_token_id=text_config.eos_token_id,
            architectures=['Pi0VLAForActionPrediction'],
        )

    @classmethod
    def from_paligemma_config(
        cls,
        base_config: PaliGemmaConfig,
        *,
        paligemma_model_name_or_path: Optional[str] = None,
        action_dim: int = 32,
        action_horizon: int = 50,
        state_dim: Optional[int] = None,
        pi05: bool = False,
        max_token_len: int = 48,
        num_images: int = 3,
        vlm_attention_mode: str = 'bidirectional',
        action_route_mode: str = 'expert',
        action_expert_hidden_size: Optional[int] = None,
        action_expert_intermediate_size: Optional[int] = None,
        action_expert_num_hidden_layers: Optional[int] = None,
        action_expert_num_attention_heads: Optional[int] = None,
        action_expert_num_key_value_heads: Optional[int] = None,
        action_expert_head_dim: Optional[int] = None,
        tokenizer_model_path: Optional[str] = None,
    ) -> 'VLAConfig':
        return cls.from_base_model_config(
            base_config,
            base_model_name_or_path=paligemma_model_name_or_path,
            action_dim=action_dim,
            action_horizon=action_horizon,
            state_dim=state_dim,
            pi05=pi05,
            max_token_len=max_token_len,
            num_images=num_images,
            vlm_attention_mode=vlm_attention_mode,
            action_route_mode=action_route_mode,
            action_expert_hidden_size=action_expert_hidden_size,
            action_expert_intermediate_size=action_expert_intermediate_size,
            action_expert_num_hidden_layers=action_expert_num_hidden_layers,
            action_expert_num_attention_heads=action_expert_num_attention_heads,
            action_expert_num_key_value_heads=action_expert_num_key_value_heads,
            action_expert_head_dim=action_expert_head_dim,
            tokenizer_model_path=tokenizer_model_path,
        )

    @classmethod
    def from_base_model_config_dict(
        cls,
        base_config_dict: Dict[str, Any],
        *,
        base_model_name_or_path: Optional[str] = None,
        action_dim: int = 32,
        action_horizon: int = 50,
        state_dim: Optional[int] = None,
        pi05: bool = False,
        max_token_len: int = 48,
        num_images: int = 3,
        vlm_attention_mode: str = 'bidirectional',
        action_route_mode: str = 'expert',
        action_expert_hidden_size: Optional[int] = None,
        action_expert_intermediate_size: Optional[int] = None,
        action_expert_num_hidden_layers: Optional[int] = None,
        action_expert_num_attention_heads: Optional[int] = None,
        action_expert_num_key_value_heads: Optional[int] = None,
        action_expert_head_dim: Optional[int] = None,
        tokenizer_model_path: Optional[str] = None,
    ) -> 'VLAConfig':
        base_model_type = base_config_dict.get('model_type')
        if base_model_type == 'paligemma':
            return cls.from_base_model_config(
                PaliGemmaConfig.from_dict(copy.deepcopy(base_config_dict)),
                base_model_name_or_path=base_model_name_or_path,
                action_dim=action_dim,
                action_horizon=action_horizon,
                state_dim=state_dim,
                pi05=pi05,
                max_token_len=max_token_len,
                num_images=num_images,
                vlm_attention_mode=vlm_attention_mode,
                action_route_mode=action_route_mode,
                action_expert_hidden_size=action_expert_hidden_size,
                action_expert_intermediate_size=action_expert_intermediate_size,
                action_expert_num_hidden_layers=action_expert_num_hidden_layers,
                action_expert_num_attention_heads=action_expert_num_attention_heads,
                action_expert_num_key_value_heads=action_expert_num_key_value_heads,
                action_expert_head_dim=action_expert_head_dim,
                tokenizer_model_path=tokenizer_model_path,
            )

        if base_model_type != 'qwen3_vl':
            raise ValueError(f'Unsupported VLA base model type: {base_model_type}')

        text_config = copy.deepcopy(base_config_dict.get('text_config') or {})
        hidden_size = text_config['hidden_size']
        num_attention_heads = text_config['num_attention_heads']
        num_key_value_heads = text_config.get('num_key_value_heads') or num_attention_heads
        head_dim = text_config.get('head_dim', hidden_size // num_attention_heads)
        expert_hidden = action_expert_hidden_size or hidden_size
        expert_num_heads = action_expert_num_attention_heads or num_attention_heads
        expert_head_dim = action_expert_head_dim or head_dim
        return cls(
            base_model_type=base_model_type,
            base_model_config=copy.deepcopy(base_config_dict),
            base_model_name_or_path=base_model_name_or_path,
            action_dim=action_dim,
            action_horizon=action_horizon,
            state_dim=state_dim or action_dim,
            pi05=pi05,
            max_token_len=max_token_len,
            num_images=num_images,
            vlm_attention_mode=vlm_attention_mode,
            action_route_mode=action_route_mode,
            action_expert_hidden_size=expert_hidden,
            action_expert_intermediate_size=action_expert_intermediate_size or text_config['intermediate_size'],
            action_expert_num_hidden_layers=action_expert_num_hidden_layers or text_config['num_hidden_layers'],
            action_expert_num_attention_heads=expert_num_heads,
            action_expert_num_key_value_heads=action_expert_num_key_value_heads or num_key_value_heads,
            action_expert_head_dim=expert_head_dim,
            tokenizer_model_path=tokenizer_model_path,
            pad_token_id=text_config.get('pad_token_id'),
            bos_token_id=text_config.get('bos_token_id'),
            eos_token_id=text_config.get('eos_token_id'),
            architectures=['Pi0VLAForActionPrediction'],
        )


class OpenPiSentencePieceTokenizer:

    def __init__(self, model_file: str) -> None:
        self.model_file = model_file
        self.sp_model = spm.SentencePieceProcessor(model_file=model_file)
        self.model_input_names = ['input_ids', 'attention_mask']
        self.pad_token_id = self.sp_model.pad_id()
        self.eos_token_id = self.sp_model.eos_id()
        self.bos_token_id = self.sp_model.bos_id()
        self.unk_token_id = self.sp_model.unk_id()
        self.pad_token = self.sp_model.id_to_piece(self.pad_token_id)
        self.eos_token = self.sp_model.id_to_piece(self.eos_token_id)
        self.bos_token = self.sp_model.id_to_piece(self.bos_token_id)
        self.unk_token = self.sp_model.id_to_piece(self.unk_token_id)

    def __len__(self) -> int:
        return self.sp_model.vocab_size()

    def add_special_tokens(self, special_tokens_dict) -> int:
        return 0

    def convert_tokens_to_ids(self, token: str) -> int:
        token_id = self.sp_model.piece_to_id(token)
        if token_id < 0:
            return self.unk_token_id
        return token_id

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> List[int]:
        input_ids = self.sp_model.encode(text, out_type=int)
        if add_special_tokens:
            input_ids = [self.bos_token_id] + input_ids
        return input_ids

    def __call__(self, text: str, add_special_tokens: bool = True, return_attention_mask: bool = False, **kwargs):
        input_ids = self.encode(text, add_special_tokens=add_special_tokens, **kwargs)
        outputs = {'input_ids': input_ids}
        if return_attention_mask:
            outputs['attention_mask'] = [1] * len(input_ids)
        return outputs

    def decode(self, input_ids, skip_special_tokens: bool = False, **kwargs) -> str:
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if skip_special_tokens:
            special_ids = {self.pad_token_id, self.eos_token_id, self.bos_token_id}
            input_ids = [token_id for token_id in input_ids if token_id not in special_ids]
        return self.sp_model.decode(input_ids)

    def batch_decode(self, sequences, skip_special_tokens: bool = False, **kwargs) -> List[str]:
        return [self.decode(sequence, skip_special_tokens=skip_special_tokens, **kwargs) for sequence in sequences]


class OpenPiVLAProcessor:

    def __init__(self, tokenizer_model_path: str, image_size: int = 224) -> None:
        self.tokenizer = OpenPiSentencePieceTokenizer(tokenizer_model_path)
        self.image_processor = SiglipImageProcessor(size={'height': image_size, 'width': image_size})
        self.image_seq_length = (image_size // 14)**2


def _get_paligemma_image_size(config: VLAConfig) -> int:
    paligemma_config = getattr(config, 'paligemma_config', {}) or {}
    vision_config = paligemma_config.get('vision_config', {}) if isinstance(paligemma_config, dict) else {}
    image_size = vision_config.get('image_size', 224)
    return int(image_size)


def _is_qwen3_vl_base_model_type(base_model_type: Optional[str]) -> bool:
    return base_model_type == 'qwen3_vl'


def _import_qwen3_vl_classes() -> Dict[str, Any]:
    try:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLTextModel,
            eager_attention_forward as qwen3_vl_eager_attention_forward,
        )
    except ImportError as e:
        raise ImportError(
            'Qwen3-VL-backed VLA support requires a Transformers build that provides `Qwen3VL*` classes '
            '(for example transformers>=4.57).') from e
    return {
        'config_cls': Qwen3VLConfig,
        'model_cls': Qwen3VLForConditionalGeneration,
        'text_model_cls': Qwen3VLTextModel,
        'eager_attention_forward': qwen3_vl_eager_attention_forward,
    }


def _get_ms_swift_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


def _get_workspace_root() -> str:
    return os.path.abspath(os.path.join(_get_ms_swift_root(), '..'))


def _get_openpi_repo_root() -> str:
    return os.path.join(_get_workspace_root(), 'openpi')


def _get_openpi_python() -> str:
    return os.path.join(_get_openpi_repo_root(), '.venv', 'bin', 'python')


def _get_ms_swift_python() -> str:
    return sys.executable


def _is_openpi_orbax_checkpoint(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(model_dir, 'params', '_METADATA'))


def _resolve_tokenizer_model_path(model_dir: str, config: Optional[VLAConfig] = None) -> Optional[str]:
    tokenizer_model_path = getattr(config, 'tokenizer_model_path', None) if config is not None else None
    candidate_paths = []
    if tokenizer_model_path:
        if os.path.isabs(tokenizer_model_path):
            candidate_paths.append(tokenizer_model_path)
        else:
            candidate_paths.append(os.path.join(model_dir, tokenizer_model_path))
    candidate_paths.extend([
        os.path.join(model_dir, 'paligemma_tokenizer.model'),
        '/home/smap/.cache/openpi/big_vision/paligemma_tokenizer.model',
    ])
    for path in candidate_paths:
        if path and os.path.isfile(path):
            return path
    return None


def _get_openpi_converted_dir(model_dir: str) -> str:
    return os.path.join(model_dir, 'ms_swift_vla')


def _get_openpi_pytorch_dir(model_dir: str) -> str:
    return os.path.join(model_dir, 'openpi_pytorch')


def _get_openpi_sibling_pytorch_dir(model_dir: str) -> str:
    base_dir = os.path.abspath(model_dir)
    parent_dir = os.path.dirname(base_dir)
    name = os.path.basename(base_dir)
    if name.endswith('_base'):
        return os.path.join(parent_dir, f'{name}_pytorch')
    return ''


def _has_openpi_pytorch_files(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(model_dir, 'config.json')) and os.path.isfile(
        os.path.join(model_dir, 'model.safetensors'))


def _has_valid_openpi_vla_files(model_dir: str) -> bool:
    config_path = os.path.join(model_dir, 'config.json')
    model_path = os.path.join(model_dir, 'model.safetensors')
    if not (os.path.isfile(config_path) and os.path.isfile(model_path)):
        return False
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
    except Exception:
        return False
    return config_dict.get('model_type') == VLAConfig.model_type


def _infer_openpi_config_name(model_dir: str) -> str:
    checkpoint_name = os.path.basename(os.path.abspath(model_dir))
    if checkpoint_name == 'pi0_base':
        return 'pi0_droid'
    if checkpoint_name == 'pi05_base':
        return 'pi05_droid'
    raise ValueError(
        'Unable to infer the openpi `config_name` for checkpoint '
        f'`{checkpoint_name}`. Please extend `_infer_openpi_config_name` for this checkpoint.')


def _ensure_openpi_pytorch_checkpoint(model_dir: str) -> str:
    output_dir = _get_openpi_pytorch_dir(model_dir)
    if _has_openpi_pytorch_files(output_dir):
        return output_dir
    sibling_dir = _get_openpi_sibling_pytorch_dir(model_dir)
    if sibling_dir and _has_openpi_pytorch_files(sibling_dir):
        return sibling_dir

    env = os.environ.copy()
    env.setdefault('UV_CACHE_DIR', '/tmp/uv')
    env.setdefault('JAX_PLATFORMS', 'cpu')
    env.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    subprocess.run(
        [
            'uv', 'run', 'examples/convert_jax_model_to_pytorch.py', '--checkpoint_dir', model_dir, '--config_name',
            _infer_openpi_config_name(model_dir), '--output_path', output_dir
        ],
        check=True,
        cwd=_get_openpi_repo_root(),
        env=env,
    )
    return output_dir


def _ensure_openpi_vla_checkpoint(model_dir: str) -> str:
    converted_dir = _get_openpi_converted_dir(model_dir)
    if _has_valid_openpi_vla_files(converted_dir):
        return converted_dir

    openpi_pytorch_dir = _ensure_openpi_pytorch_checkpoint(model_dir)

    converter_script = os.path.join(_get_ms_swift_root(), 'scripts', 'convert_openpi_pytorch_to_vla.py')
    if not os.path.isfile(converter_script):
        raise FileNotFoundError(f'Converter script not found: {converter_script}')

    env = os.environ.copy()
    pythonpath = [p for p in [env.get('PYTHONPATH'), _get_ms_swift_root()] if p]
    env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    subprocess.run(
        [_get_ms_swift_python(), converter_script, '--input-dir', openpi_pytorch_dir, '--output-dir', converted_dir],
        check=True,
        env=env,
    )
    return converted_dir


def _get_vla_no_split_module_classes(model: 'Pi0VLAForActionPrediction') -> List[str]:
    no_split_module_classes = []
    for module in (model.vlm_language_model, model.action_expert):
        layers = getattr(module, 'layers', None)
        if layers:
            no_split_module_classes.append(layers[0].__class__.__name__)
    return list(dict.fromkeys(no_split_module_classes))


def _apply_vla_device_map(model: 'Pi0VLAForActionPrediction',
                          device_map,
                          max_memory=None) -> 'Pi0VLAForActionPrediction':
    if device_map in {None, 'cpu'}:
        return model
    if isinstance(device_map, str) and device_map != 'auto':
        return model.to(device_map)

    try:
        from accelerate import dispatch_model
        from accelerate.utils import infer_auto_device_map
    except ImportError as e:
        raise ImportError('Loading VLA from a base VLM checkpoint with `device_map` requires `accelerate`.') from e

    resolved_device_map = device_map
    if device_map == 'auto':
        infer_kwargs = {}
        if max_memory is not None:
            infer_kwargs['max_memory'] = max_memory
        no_split_module_classes = _get_vla_no_split_module_classes(model)
        if no_split_module_classes:
            infer_kwargs['no_split_module_classes'] = no_split_module_classes
        resolved_device_map = infer_auto_device_map(model, **infer_kwargs)
    return dispatch_model(model, device_map=resolved_device_map)


def sample_beta(alpha: float, beta: float, batch_size: int, device: torch.device) -> torch.Tensor:
    dist = torch.distributions.Beta(
        torch.as_tensor(alpha, dtype=torch.float32, device=device),
        torch.as_tensor(beta, dtype=torch.float32, device=device))
    return dist.sample((batch_size,))


def create_sinusoidal_pos_embedding(time: torch.Tensor, dimension: int, min_period: float, max_period: float) -> Tensor:
    if dimension % 2 != 0:
        raise ValueError(f'dimension ({dimension}) must be divisible by 2')
    if time.ndim != 1:
        raise ValueError('`time` is expected to be of shape [batch_size].')
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64, device=time.device)
    period = min_period * (max_period / min_period)**fraction
    scaling = (2 * math.pi) / period
    sin_input = scaling[None, :] * time[:, None].to(torch.float64)
    emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return emb.to(time.dtype)


def make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class OpenPiGemmaRMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6, cond_dim: Optional[int] = None):
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.cond_dim = cond_dim
        if cond_dim is None:
            self.weight = nn.Parameter(torch.zeros(dim))
            self.dense = None
        else:
            self.weight = None
            self.dense = nn.Linear(cond_dim, dim * 3, bias=True)
            nn.init.zeros_(self.dense.weight)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dtype = x.dtype
        normed_inputs = self._norm(x)
        if cond is None or self.dense is None:
            if self.weight is not None:
                normed_inputs = normed_inputs * (1.0 + self.weight.float())
            return normed_inputs.to(dtype), None
        modulation = self.dense(cond.to(dtype=self.dense.weight.dtype))
        if x.ndim == 3:
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        normed_inputs = normed_inputs * (1.0 + scale.to(torch.float32)) + shift.to(torch.float32)
        return normed_inputs.to(dtype), gate.to(dtype)


class Pi0VLAForActionPrediction(PreTrainedModel):
    config_class = VLAConfig
    base_model_prefix = 'model'
    supports_gradient_checkpointing = False

    def __init__(self, config: VLAConfig):
        super().__init__(config)
        self.base_model_type = getattr(config, 'base_model_type', None) or 'paligemma'
        self.pi05 = bool(getattr(config, 'pi05', False))
        self._qwen3_vl_runtime = None

        if self.base_model_type == 'paligemma':
            base_model_config = PaliGemmaConfig.from_dict(copy.deepcopy(config.base_model_config or config.paligemma_config))
            text_config = base_model_config.text_config
            self._validate_action_expert_layout(text_config, base_model_type='PaliGemma')

            self.vlm = PaliGemmaForConditionalGeneration(base_model_config)
            expert_config = GemmaConfig(
                vocab_size=text_config.vocab_size,
                hidden_size=config.action_expert_hidden_size,
                intermediate_size=config.action_expert_intermediate_size,
                num_hidden_layers=config.action_expert_num_hidden_layers,
                num_attention_heads=config.action_expert_num_attention_heads,
                num_key_value_heads=config.action_expert_num_key_value_heads,
                head_dim=config.action_expert_head_dim,
                hidden_activation=getattr(text_config, 'hidden_activation', 'gelu_pytorch_tanh'),
                pad_token_id=text_config.pad_token_id,
                bos_token_id=text_config.bos_token_id,
                eos_token_id=text_config.eos_token_id,
                attention_bias=getattr(text_config, 'attention_bias', False),
                attention_dropout=getattr(text_config, 'attention_dropout', 0.0),
                rms_norm_eps=text_config.rms_norm_eps,
                max_position_embeddings=text_config.max_position_embeddings,
                rope_theta=getattr(text_config, 'rope_theta', 10000.0),
            )
            self.action_expert = GemmaModel(expert_config)
            self._supports_action_expert_adarms_forward = (
                'adarms_cond' in inspect.signature(self.action_expert.forward).parameters)
            self.paligemma = self.vlm
        elif _is_qwen3_vl_base_model_type(self.base_model_type):
            if self.pi05:
                raise NotImplementedError(
                    'Qwen3-VL-backed VLA currently supports `pi05=False` only. '
                    'The pi05 path still requires adaRMS-aware action-expert layers.')
            qwen3_vl_runtime = _import_qwen3_vl_classes()
            self._qwen3_vl_runtime = qwen3_vl_runtime
            base_model_config = qwen3_vl_runtime['config_cls'].from_dict(copy.deepcopy(config.base_model_config))
            text_config = base_model_config.text_config
            self._validate_action_expert_layout(text_config, base_model_type='Qwen3-VL')

            self.vlm = qwen3_vl_runtime['model_cls'](base_model_config)
            expert_config = copy.deepcopy(base_model_config.text_config)
            expert_config.hidden_size = config.action_expert_hidden_size
            expert_config.intermediate_size = config.action_expert_intermediate_size
            expert_config.num_hidden_layers = config.action_expert_num_hidden_layers
            expert_config.num_attention_heads = config.action_expert_num_attention_heads
            expert_config.num_key_value_heads = config.action_expert_num_key_value_heads
            expert_config.head_dim = config.action_expert_head_dim
            self.action_expert = qwen3_vl_runtime['text_model_cls'](expert_config)
            self._supports_action_expert_adarms_forward = False
        else:
            raise ValueError(f'Unsupported VLA base model type: {self.base_model_type}')

        self.action_in_proj = nn.Linear(config.action_dim, expert_config.hidden_size)
        self.action_out_proj = nn.Linear(expert_config.hidden_size, config.action_dim)
        if self.pi05:
            self._patch_action_expert_for_pi05(expert_config.hidden_size, expert_config.rms_norm_eps)
            self.time_mlp_in = nn.Linear(expert_config.hidden_size, expert_config.hidden_size)
            self.time_mlp_out = nn.Linear(expert_config.hidden_size, expert_config.hidden_size)
        else:
            self.state_proj = nn.Linear(config.state_dim, expert_config.hidden_size)
            self.action_time_mlp_in = nn.Linear(expert_config.hidden_size * 2, expert_config.hidden_size)
            self.action_time_mlp_out = nn.Linear(expert_config.hidden_size, expert_config.hidden_size)
        self.post_init()
        self.action_expert.embed_tokens = None

    def _validate_action_expert_layout(self, text_config: PretrainedConfig, *, base_model_type: str) -> None:
        attention_geometry = {
            'num_hidden_layers': ('number of layers', text_config.num_hidden_layers, self.config.action_expert_num_hidden_layers),
            'num_attention_heads': ('number of attention heads', text_config.num_attention_heads,
                                    self.config.action_expert_num_attention_heads),
            'num_key_value_heads': ('number of KV heads',
                                    getattr(text_config, 'num_key_value_heads', text_config.num_attention_heads),
                                    self.config.action_expert_num_key_value_heads),
            'head_dim': ('attention head dim',
                         getattr(text_config, 'head_dim', text_config.hidden_size // text_config.num_attention_heads),
                         self.config.action_expert_head_dim),
        }
        mismatches = [label for label, base_value, expert_value in attention_geometry.values() if base_value != expert_value]
        if mismatches:
            mismatch_list = ', '.join(mismatches)
            raise ValueError(
                f'The VLA expert must keep the same attention/cache geometry as the base {base_model_type} text model. '
                f'Mismatched fields: {mismatch_list}. Separate `action_expert_hidden_size` and '
                f'`action_expert_intermediate_size` are supported; separate layer count / attention geometry are not.')
        if self._use_shared_action_backbone() and text_config.hidden_size != self.config.action_expert_hidden_size:
            raise ValueError(
                'The `shared_backbone_mlp` route requires `action_expert_hidden_size` to match the base text hidden size, '
                'because the attention and input-layernorm modules are shared.')

    def _use_shared_action_backbone(self) -> bool:
        return getattr(self.config, 'action_route_mode', 'expert') == 'shared_backbone_mlp'

    def _share_action_backbone_modules(self) -> None:
        if not self._use_shared_action_backbone():
            return
        for vlm_layer, action_layer in zip(self.vlm_language_model.layers, self.action_expert.layers):
            action_layer.self_attn = vlm_layer.self_attn
            if hasattr(vlm_layer, 'input_layernorm') and hasattr(action_layer, 'input_layernorm'):
                action_layer.input_layernorm = vlm_layer.input_layernorm

    def tie_weights(self, *args, **kwargs) -> None:
        super().tie_weights(*args, **kwargs)
        self._share_action_backbone_modules()

    def apply_openpi_precision_policy(self, dtype: torch.dtype) -> None:
        if self.base_model_type != 'paligemma':
            self.to(dtype=dtype)
            return
        if dtype != torch.bfloat16:
            self.to(dtype=dtype)
            return
        self.to(dtype=torch.bfloat16)
        params_to_keep_float32 = [
            'vision_tower.vision_model.embeddings.patch_embedding.weight',
            'vision_tower.vision_model.embeddings.patch_embedding.bias',
            'vision_tower.vision_model.embeddings.position_embedding.weight',
            'input_layernorm',
            'post_attention_layernorm',
            'model.norm',
            'language_model.norm',
            'action_expert.norm',
            'state_proj',
            'action_in_proj',
            'action_out_proj',
            'action_time_mlp_in',
            'action_time_mlp_out',
            'time_mlp_in',
            'time_mlp_out',
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def get_input_embeddings(self):
        return self.vlm.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.vlm.set_input_embeddings(value)

    @property
    def vlm_language_model(self):
        if self.base_model_type == 'paligemma':
            return self.vlm.model.language_model
        return self.vlm.model.language_model

    def _patch_action_expert_for_pi05(self, hidden_size: int, eps: float) -> None:
        for layer in self.action_expert.layers:
            layer.input_layernorm = OpenPiGemmaRMSNorm(hidden_size, eps=eps, cond_dim=hidden_size)
            layer.post_attention_layernorm = OpenPiGemmaRMSNorm(hidden_size, eps=eps, cond_dim=hidden_size)
        self.action_expert.norm = OpenPiGemmaRMSNorm(hidden_size, eps=eps, cond_dim=hidden_size)

    @torch.no_grad()
    def initialize_from_base_vlm(self, model_dir: str, torch_dtype=None) -> None:
        kwargs = {'trust_remote_code': True}
        if torch_dtype not in {None, 'auto'}:
            kwargs['torch_dtype'] = torch_dtype
        kwargs['low_cpu_mem_usage'] = True

        if self.base_model_type == 'paligemma':
            base_model = PaliGemmaForConditionalGeneration.from_pretrained(model_dir, **kwargs)
            missing, unexpected = self.vlm.load_state_dict(base_model.state_dict(), strict=False)
            if unexpected:
                raise ValueError(f'Unexpected PaliGemma keys while initializing VLA: {unexpected}')
            if missing:
                logger.warning(f'Missing PaliGemma keys while initializing VLA: {missing}')
            base_text_state = base_model.model.language_model.state_dict()
        elif _is_qwen3_vl_base_model_type(self.base_model_type):
            qwen3_vl_runtime = self._qwen3_vl_runtime or _import_qwen3_vl_classes()
            base_model = qwen3_vl_runtime['model_cls'].from_pretrained(model_dir, **kwargs)
            missing, unexpected = self.vlm.load_state_dict(base_model.state_dict(), strict=False)
            if unexpected:
                raise ValueError(f'Unexpected Qwen3-VL keys while initializing VLA: {unexpected}')
            if missing:
                logger.warning(f'Missing Qwen3-VL keys while initializing VLA: {missing}')
            base_text_state = base_model.model.language_model.state_dict()
        else:
            raise ValueError(f'Unsupported VLA base model type: {self.base_model_type}')

        expert_state = self.action_expert.state_dict()
        expert_init_state = {k: v for k, v in base_text_state.items() if k in expert_state and expert_state[k].shape == v.shape}
        missing, unexpected = self.action_expert.load_state_dict(expert_init_state, strict=False)
        if unexpected:
            raise ValueError(f'Unexpected action expert keys while initializing VLA: {unexpected}')
        if missing:
            logger.warning(f'Missing action expert keys while initializing VLA: {missing}')
        del base_model
        self._share_action_backbone_modules()

    @torch.no_grad()
    def initialize_from_paligemma(self, model_dir: str, torch_dtype=None) -> None:
        self.initialize_from_base_vlm(model_dir, torch_dtype=torch_dtype)

    def sample_noise(self, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        time_beta = sample_beta(1.5, 1.0, batch_size, device)
        return time_beta * 0.999 + 0.001

    def _vlm_attention_mode(self) -> str:
        return getattr(self.config, 'vlm_attention_mode', 'bidirectional')

    def _prefix_att_mask_value(self) -> int:
        return 1 if self._vlm_attention_mode() == 'causal' else 0

    def _set_qwen_text_is_causal(self, text_model: nn.Module, is_causal: bool) -> None:
        if hasattr(text_model, 'config'):
            setattr(text_model.config, 'is_causal', is_causal)

    def _prepare_qwen_suffix_position_ids(
        self,
        batch_size: int,
        suffix_len: int,
        past_key_values,
        rope_deltas: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        past_key_values_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = torch.arange(
            past_key_values_length, past_key_values_length + suffix_len, device=device, dtype=torch.long)
        position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1)
        if rope_deltas is not None:
            delta = rope_deltas.to(device=device, dtype=torch.long)
            if delta.ndim == 2:
                delta = delta[:, :1]
            elif delta.ndim == 1:
                delta = delta[:, None]
            position_ids = position_ids + delta.view(1, batch_size, 1)
        return position_ids

    def _prepare_qwen_prefix(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor,
                             image_grid_thw: torch.Tensor, token_type_ids: Optional[torch.Tensor]) -> Dict[str, Any]:
        if image_grid_thw is None:
            raise ValueError('`image_grid_thw` is required for a Qwen3-VL-backed VLA prefix.')
        qwen_model = self.vlm.model
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids, dtype=torch.int64)
            token_type_ids = token_type_ids.masked_fill(input_ids == self.vlm.config.image_token_id, 1)
        token_type_ids = token_type_ids.to(device=input_ids.device, dtype=torch.int64)
        inputs_embeds = self.vlm.get_input_embeddings()(input_ids)

        image_outputs = self.vlm.get_image_features(
            pixel_values=pixel_values, image_grid_thw=image_grid_thw, return_dict=True)
        image_embeds = torch.cat(list(image_outputs.pooler_output), dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = qwen_model.get_placeholder_mask(
            input_ids=input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        position_ids = qwen_model.compute_3d_position_ids(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            past_key_values=None,
            mm_token_type_ids=token_type_ids,
        )
        return {
            'inputs_embeds': inputs_embeds,
            'attention_mask': attention_mask,
            'position_ids': position_ids,
            'visual_pos_masks': image_mask[..., 0],
            'deepstack_visual_embeds': image_outputs.deepstack_features,
            'rope_deltas': getattr(qwen_model, 'rope_deltas', None),
        }

    def embed_prefix(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor,
                     image_masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids is None:
            raise ValueError('`input_ids` is required for VLA prefix embedding.')
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if pixel_values is None:
            raise ValueError('`pixel_values` is required for VLA prefix embedding.')
        if image_masks is None:
            image_masks = torch.ones((input_ids.shape[0], self.config.num_images),
                                     dtype=torch.bool,
                                     device=input_ids.device)

        image_masks = image_masks.to(device=input_ids.device, dtype=torch.bool)
        batch_size, num_images = image_masks.shape
        if pixel_values.shape[0] != batch_size * num_images:
            raise ValueError(
                f'`pixel_values` first dim ({pixel_values.shape[0]}) must equal batch_size*num_images '
                f'({batch_size * num_images}).')
        pixel_values = pixel_values.view(batch_size, num_images, *pixel_values.shape[1:])

        embs = []
        pad_masks = []
        att_masks = []

        for image_idx in range(num_images):
            image = pixel_values[:, image_idx]
            image_outputs = self.vlm.model.get_image_features(image)
            image_tokens = image_outputs.pooler_output if hasattr(image_outputs, 'pooler_output') else image_outputs
            embs.append(image_tokens)
            image_mask = image_masks[:, image_idx].unsqueeze(1).expand(-1, image_tokens.shape[1])
            pad_masks.append(image_mask)
            att_masks.extend([self._prefix_att_mask_value()] * image_tokens.shape[1])

        lang_emb = self.vlm_language_model.embed_tokens(input_ids)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(attention_mask.to(dtype=torch.bool, device=input_ids.device))
        att_masks.extend([self._prefix_att_mask_value()] * lang_emb.shape[1])

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.int64, device=embs.device)[None, :].expand(batch_size, -1)
        return embs, pad_masks, att_masks

    def embed_suffix(
        self,
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        dtype = self.action_in_proj.weight.dtype
        noisy_actions = noisy_actions.to(dtype=dtype)
        timestep = timestep.to(device=noisy_actions.device, dtype=dtype)

        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        action_emb = self.action_in_proj(noisy_actions)

        if not self.pi05:
            state = state.to(device=noisy_actions.device, dtype=dtype)
            state_emb = self.state_proj(state)
            time_emb = time_emb[:, None, :].expand(-1, noisy_actions.shape[1], -1)
            action_time_emb = torch.cat([action_emb, time_emb], dim=-1)
            action_time_emb = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(action_time_emb)))
            suffix_embs = torch.cat([state_emb[:, None, :], action_time_emb], dim=1)
            att_mask_values = [1, 1] + [0] * (noisy_actions.shape[1] - 1)
            adarms_cond = None
        else:
            time_emb = self.time_mlp_out(F.silu(self.time_mlp_in(time_emb)))
            adarms_cond = F.silu(time_emb)
            suffix_embs = action_emb
            att_mask_values = [1] + [0] * (noisy_actions.shape[1] - 1)

        pad_masks = torch.ones(suffix_embs.shape[:2], dtype=torch.bool, device=suffix_embs.device)
        att_masks = torch.tensor(att_mask_values, dtype=torch.int64, device=suffix_embs.device)[None, :].expand(
            suffix_embs.shape[0], -1)
        return suffix_embs, pad_masks, att_masks, adarms_cond

    def _prepare_attention_mask_4d(self, pad_masks: torch.Tensor, att_masks: torch.Tensor,
                                   dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        mask_value = torch.tensor(-2.3819763e38, dtype=torch.float32, device=pad_masks.device)
        attention_mask = torch.where(att_2d_masks[:, None], 0.0, mask_value)
        position_ids = torch.cumsum(pad_masks.to(dtype=torch.long), dim=1) - 1
        return attention_mask, position_ids

    @staticmethod
    def _run_norm_layer(norm_layer: nn.Module, hidden_states: torch.Tensor,
                        cond: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        try:
            norm_output = norm_layer(hidden_states, cond=cond)
        except TypeError:
            norm_output = norm_layer(hidden_states)
        if isinstance(norm_output, tuple):
            return norm_output[0], norm_output[1]
        return norm_output, None

    @staticmethod
    def _gated_residual(x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
        gated_residual = getattr(modeling_gemma, '_gated_residual', None)
        if gated_residual is not None:
            return gated_residual(x, y, gate)
        if gate is None:
            return x + y
        return x + y * gate

    def _merged_gemma_forward(
        self,
        prefix_embs: torch.Tensor,
        suffix_embs: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        adarms_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        models = [self.vlm_language_model, self.action_expert]
        num_layers = self.config.action_expert_num_hidden_layers

        common_dtype = self.vlm_language_model.layers[0].self_attn.q_proj.weight.dtype
        hidden_states_list = [prefix_embs.to(dtype=common_dtype), suffix_embs.to(dtype=common_dtype)]
        dummy_states = prefix_embs.new_zeros(prefix_embs.shape[0], attention_mask.shape[-1], prefix_embs.shape[-1]).to(
            dtype=common_dtype)
        position_embeddings = self.vlm_language_model.rotary_emb(dummy_states, position_ids=position_ids)

        for layer_idx in range(num_layers):
            normed_states = []
            layer_conds = []
            query_states = []
            key_states = []
            value_states = []
            layer_gates = []
            seq_lens = []

            for model_idx, (hidden_states, model) in enumerate(zip(hidden_states_list, models)):
                layer = model.layers[layer_idx]
                layer_cond = adarms_cond if (self.pi05 and model_idx == 1) else None
                hidden_states_norm, input_gate = self._run_norm_layer(layer.input_layernorm, hidden_states, layer_cond)
                hidden_shape = (*hidden_states_norm.shape[:-1], -1, layer.self_attn.head_dim)

                query_state = layer.self_attn.q_proj(hidden_states_norm).view(hidden_shape).transpose(1, 2)
                key_state = layer.self_attn.k_proj(hidden_states_norm).view(hidden_shape).transpose(1, 2)
                value_state = layer.self_attn.v_proj(hidden_states_norm).view(hidden_shape).transpose(1, 2)

                normed_states.append(hidden_states_norm)
                layer_conds.append(layer_cond)
                query_states.append(query_state)
                key_states.append(key_state)
                value_states.append(value_state)
                layer_gates.append(input_gate)
                seq_lens.append(hidden_states.shape[1])

            query_states = torch.cat(query_states, dim=2)
            key_states = torch.cat(key_states, dim=2)
            value_states = torch.cat(value_states, dim=2)
            cos, sin = position_embeddings
            query_states, key_states = modeling_gemma.apply_rotary_pos_emb(query_states, key_states, cos, sin)

            attn_output, _ = modeling_gemma.eager_attention_forward(
                self.vlm_language_model.layers[layer_idx].self_attn,
                query_states,
                key_states,
                value_states,
                attention_mask,
                scaling=self.vlm_language_model.layers[layer_idx].self_attn.scaling,
                dropout=0.0,
            )
            attn_output = attn_output.reshape(attn_output.shape[0], attn_output.shape[1], -1)

            start = 0
            new_hidden_states = []
            for hidden_states, hidden_states_norm, model, layer_cond, input_gate, seq_len in zip(
                    hidden_states_list, normed_states, models, layer_conds, layer_gates, seq_lens):
                layer = model.layers[layer_idx]
                layer_attn = attn_output[:, start:start + seq_len]
                start += seq_len

                layer_attn = layer_attn.to(dtype=layer.self_attn.o_proj.weight.dtype)
                layer_attn = layer.self_attn.o_proj(layer_attn)
                hidden_states = self._gated_residual(hidden_states, layer_attn.to(hidden_states.dtype), input_gate)

                mlp_input, post_gate = self._run_norm_layer(layer.post_attention_layernorm, hidden_states, layer_cond)
                mlp_input = mlp_input.to(dtype=layer.mlp.gate_proj.weight.dtype)
                mlp_output = layer.mlp(mlp_input)
                hidden_states = self._gated_residual(hidden_states, mlp_output.to(hidden_states.dtype), post_gate)
                new_hidden_states.append(hidden_states)
            hidden_states_list = new_hidden_states

        prefix_output, _ = self._run_norm_layer(self.vlm_language_model.norm, hidden_states_list[0], None)
        suffix_cond = adarms_cond if self.pi05 else None
        suffix_output, _ = self._run_norm_layer(self.action_expert.norm, hidden_states_list[1], suffix_cond)
        return prefix_output, suffix_output

    def _compute_action_flow(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pixel_values: torch.Tensor,
                             image_masks: torch.Tensor, state: torch.Tensor, noisy_actions: torch.Tensor,
                             timestep: torch.Tensor) -> torch.Tensor:
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(input_ids, attention_mask, pixel_values,
                                                                            image_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, noisy_actions, timestep)
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        attn_4d, position_ids = self._prepare_attention_mask_4d(pad_masks, att_masks, prefix_embs.dtype)

        _, suffix_output = self._merged_gemma_forward(prefix_embs, suffix_embs, attn_4d, position_ids, adarms_cond)
        action_tokens = suffix_output[:, -self.config.action_horizon:]
        action_tokens = action_tokens.to(dtype=self.action_out_proj.weight.dtype)
        action_flow = self.action_out_proj(action_tokens)
        return action_flow.to(dtype=torch.float32)

    def _compute_qwen_action_flow(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        token_type_ids: Optional[torch.Tensor],
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        prefix = self._prepare_qwen_prefix(input_ids, attention_mask, pixel_values, image_grid_thw, token_type_ids)
        prefix_attention_mask = prefix['attention_mask']
        prefix_position_ids = prefix['position_ids']

        self._set_qwen_text_is_causal(self.vlm_language_model, self._vlm_attention_mode() == 'causal')
        self.vlm_language_model.config._attn_implementation = 'eager'  # noqa: SLF001
        prefix_outputs = self.vlm_language_model(
            inputs_embeds=prefix['inputs_embeds'],
            attention_mask=prefix_attention_mask,
            position_ids=prefix_position_ids,
            past_key_values=None,
            use_cache=True,
            return_dict=True,
            visual_pos_masks=prefix['visual_pos_masks'],
            deepstack_visual_embeds=prefix['deepstack_visual_embeds'],
        )
        past_key_values = prefix_outputs.past_key_values

        suffix_embs, suffix_pad_masks, suffix_att_masks, _ = self.embed_suffix(state, noisy_actions, timestep)
        prefix_pad_masks = prefix_attention_mask.to(dtype=torch.bool)
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        mask_value = torch.tensor(torch.finfo(suffix_embs.dtype).min, dtype=suffix_embs.dtype, device=suffix_embs.device)
        full_att_2d_masks_4d = torch.where(full_att_2d_masks[:, None], 0.0, mask_value)
        position_ids = self._prepare_qwen_suffix_position_ids(
            batch_size, suffix_len, past_key_values, prefix['rope_deltas'], suffix_embs.device)

        self.action_expert.config._attn_implementation = 'eager'  # noqa: SLF001
        suffix_outputs = self.action_expert(
            inputs_embeds=suffix_embs,
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=False,
            return_dict=True,
        )
        suffix_out = suffix_outputs.last_hidden_state[:, -self.config.action_horizon:]
        suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)
        action_flow = self.action_out_proj(suffix_out)
        return action_flow.to(dtype=torch.float32)

    def _sample_actions_qwen(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        token_type_ids: Optional[torch.Tensor],
        state: torch.Tensor,
        noise: Optional[torch.Tensor],
        num_inference_steps: int,
    ) -> torch.Tensor:
        device = state.device
        batch_size = state.shape[0]
        if noise is None:
            noise = self.sample_noise((batch_size, self.config.action_horizon, self.config.action_dim), device)

        prefix = self._prepare_qwen_prefix(input_ids, attention_mask, pixel_values, image_grid_thw, token_type_ids)

        self._set_qwen_text_is_causal(self.vlm_language_model, self._vlm_attention_mode() == 'causal')
        self.vlm_language_model.config._attn_implementation = 'eager'  # noqa: SLF001
        prefix_outputs = self.vlm_language_model(
            inputs_embeds=prefix['inputs_embeds'],
            attention_mask=prefix['attention_mask'],
            position_ids=prefix['position_ids'],
            past_key_values=None,
            use_cache=True,
            return_dict=True,
            visual_pos_masks=prefix['visual_pos_masks'],
            deepstack_visual_embeds=prefix['deepstack_visual_embeds'],
        )
        past_key_values = prefix_outputs.past_key_values
        prefix_pad_masks = prefix['attention_mask'].to(dtype=torch.bool)

        dt = torch.tensor(-1.0 / num_inference_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            timestep = time.expand(batch_size)
            v_t = self._denoise_step_with_qwen_prefix_cache(
                state, prefix_pad_masks, past_key_values, x_t, timestep, prefix['rope_deltas'])
            x_t = x_t + dt * v_t
            time = time + dt
        return x_t

    def sample_actions(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        image_masks: Optional[torch.Tensor] = None,
        state: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        num_inference_steps: int = 10,
    ) -> torch.Tensor:
        if _is_qwen3_vl_base_model_type(self.base_model_type):
            if attention_mask is None:
                attention_mask = input_ids.ne(self.config.pad_token_id)
            return self._sample_actions_qwen(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                token_type_ids=token_type_ids,
                state=state,
                noise=noise,
                num_inference_steps=num_inference_steps,
            )

        if self.pi05 and not self._supports_action_expert_adarms_forward:
            return self._sample_actions_recompute(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_masks=image_masks,
                state=state,
                noise=noise,
                num_inference_steps=num_inference_steps,
            )

        device = state.device
        batch_size = state.shape[0]
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if image_masks is None:
            image_masks = torch.ones((batch_size, self.config.num_images), dtype=torch.bool, device=device)
        if noise is None:
            noise = self.sample_noise((batch_size, self.config.action_horizon, self.config.action_dim), device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(input_ids, attention_mask, pixel_values, image_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        mask_value = torch.tensor(-2.3819763e38, dtype=torch.float32, device=prefix_embs.device)
        prefix_att_2d_masks_4d = torch.where(prefix_att_2d_masks[:, None], 0.0, mask_value)
        prefix_position_ids = torch.cumsum(prefix_pad_masks.to(dtype=torch.long), dim=1) - 1

        # Match OpenPI inference path: cache prefix K/V once and denoise only suffix tokens.
        self.vlm_language_model.config._attn_implementation = 'eager'  # noqa: SLF001
        prefix_outputs = self.vlm_language_model(
            inputs_embeds=prefix_embs,
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            use_cache=True,
            return_dict=True,
        )
        past_key_values = prefix_outputs.past_key_values

        dt = torch.tensor(-1.0 / num_inference_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            timestep = time.expand(batch_size)
            v_t = self._denoise_step_with_prefix_cache(state, prefix_pad_masks, past_key_values, x_t, timestep)
            x_t = x_t + dt * v_t
            time = time + dt
        return x_t

    def _sample_actions_recompute(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        pixel_values: torch.Tensor,
        image_masks: Optional[torch.Tensor],
        state: torch.Tensor,
        noise: Optional[torch.Tensor],
        num_inference_steps: int,
    ) -> torch.Tensor:
        device = state.device
        batch_size = state.shape[0]
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if image_masks is None:
            image_masks = torch.ones((batch_size, self.config.num_images), dtype=torch.bool, device=device)
        if noise is None:
            noise = self.sample_noise((batch_size, self.config.action_horizon, self.config.action_dim), device)

        dt = torch.tensor(-1.0 / num_inference_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            timestep = time.expand(batch_size)
            v_t = self._compute_action_flow(input_ids, attention_mask, pixel_values, image_masks, state, x_t, timestep)
            x_t = x_t + dt * v_t
            time = time + dt
        return x_t

    def _denoise_step_with_prefix_cache(
        self,
        state: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks.to(dtype=torch.long), dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks.to(dtype=torch.long), dim=1) - 1

        mask_value = torch.tensor(-2.3819763e38, dtype=torch.float32, device=suffix_embs.device)
        full_att_2d_masks_4d = torch.where(full_att_2d_masks[:, None], 0.0, mask_value)
        self.action_expert.config._attn_implementation = 'eager'  # noqa: SLF001

        forward_kwargs = {
            'attention_mask': full_att_2d_masks_4d,
            'position_ids': position_ids,
            'past_key_values': past_key_values,
            'inputs_embeds': suffix_embs,
            'use_cache': False,
            'return_dict': True,
        }
        if self.pi05 and self._supports_action_expert_adarms_forward:
            forward_kwargs['adarms_cond'] = adarms_cond
        suffix_outputs = self.action_expert(**forward_kwargs)
        suffix_out = suffix_outputs.last_hidden_state[:, -self.config.action_horizon:]
        suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)
        action_flow = self.action_out_proj(suffix_out)
        return action_flow.to(dtype=torch.float32)

    def _denoise_step_with_qwen_prefix_cache(
        self,
        state: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        rope_deltas: Optional[torch.Tensor],
    ) -> torch.Tensor:
        suffix_embs, suffix_pad_masks, suffix_att_masks, _ = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        mask_value = torch.tensor(torch.finfo(suffix_embs.dtype).min, dtype=suffix_embs.dtype, device=suffix_embs.device)
        full_att_2d_masks_4d = torch.where(full_att_2d_masks[:, None], 0.0, mask_value)
        position_ids = self._prepare_qwen_suffix_position_ids(
            batch_size, suffix_len, past_key_values, rope_deltas, suffix_embs.device)

        self.action_expert.config._attn_implementation = 'eager'  # noqa: SLF001
        suffix_outputs = self.action_expert(
            inputs_embeds=suffix_embs,
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=False,
            return_dict=True,
        )
        suffix_out = suffix_outputs.last_hidden_state[:, -self.config.action_horizon:]
        suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)
        action_flow = self.action_out_proj(suffix_out)
        return action_flow.to(dtype=torch.float32)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        image_masks: Optional[torch.Tensor] = None,
        state: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
        num_inference_steps: int = 10,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> VLAOutput:
        if state is None:
            raise ValueError('`state` is required for VLA.')
        if input_ids is None:
            raise ValueError('`input_ids` is required for VLA.')
        if pixel_values is None:
            raise ValueError('`pixel_values` is required for VLA.')
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if image_masks is None:
            image_masks = torch.ones((input_ids.shape[0], self.config.num_images),
                                     dtype=torch.bool,
                                     device=input_ids.device)
        return_dict = self.config.use_return_dict if return_dict is None else return_dict

        if actions is None:
            sampled_actions = self.sample_actions(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                image_masks=image_masks,
                state=state,
                token_type_ids=token_type_ids,
                noise=noise,
                num_inference_steps=num_inference_steps,
            )
            output = VLAOutput(actions=sampled_actions)
            return output if return_dict else (sampled_actions, )

        actions = actions.to(dtype=torch.float32, device=state.device)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        time = time.to(dtype=torch.float32, device=actions.device)

        time_expanded = time[:, None, None]
        noisy_actions = time_expanded * noise + (1 - time_expanded) * actions
        flow_targets = noise - actions
        if _is_qwen3_vl_base_model_type(self.base_model_type):
            action_flows = self._compute_qwen_action_flow(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                token_type_ids=token_type_ids,
                state=state,
                noisy_actions=noisy_actions,
                timestep=time,
            )
        else:
            action_flows = self._compute_action_flow(input_ids, attention_mask, pixel_values, image_masks, state,
                                                     noisy_actions, time)
        loss = F.mse_loss(action_flows, flow_targets, reduction='mean')
        output = VLAOutput(
            loss=loss,
            action_flows=action_flows,
            flow_targets=flow_targets,
            noisy_actions=noisy_actions,
        )
        return output if return_dict else (loss, action_flows)


class VLALoader(ModelLoader):

    def get_config(self, model_dir: str) -> PretrainedConfig:
        self.converted_model_dir = None
        if _is_openpi_orbax_checkpoint(model_dir):
            self.converted_model_dir = _ensure_openpi_vla_checkpoint(model_dir)
            return VLAConfig.from_pretrained(self.converted_model_dir)
        config_dict = PretrainedConfig.get_config_dict(model_dir)[0]
        if config_dict.get('model_type') == VLAConfig.model_type:
            return VLAConfig.from_pretrained(model_dir)
        if config_dict.get('model_type') in {'paligemma', 'qwen3_vl'}:
            return VLAConfig.from_base_model_config_dict(config_dict, base_model_name_or_path=model_dir)
        base_config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        if getattr(base_config, 'model_type', None) not in {'paligemma', 'qwen3_vl'}:
            raise ValueError('VLA currently expects a PaliGemma or Qwen3-VL checkpoint as its base initialization.')
        return VLAConfig.from_base_model_config(base_config, base_model_name_or_path=model_dir)

    def get_processor(self, model_dir: str, config: PretrainedConfig) -> Processor:
        if not isinstance(config, VLAConfig):
            raise ValueError(f'Expected VLAConfig, got: {type(config)}')
        load_dir = getattr(self, 'converted_model_dir', None) or model_dir
        if config.base_model_type == 'paligemma':
            tokenizer_model_path = _resolve_tokenizer_model_path(load_dir, config)
            if tokenizer_model_path is None and load_dir != model_dir:
                tokenizer_model_path = _resolve_tokenizer_model_path(model_dir, config)
            if tokenizer_model_path is not None:
                return OpenPiVLAProcessor(tokenizer_model_path, image_size=_get_paligemma_image_size(config))
        try:
            return AutoProcessor.from_pretrained(load_dir, trust_remote_code=True)
        except OSError:
            if config.base_model_name_or_path:
                return AutoProcessor.from_pretrained(config.base_model_name_or_path, trust_remote_code=True)
            raise

    def get_model(self, model_dir: str, config: PretrainedConfig, processor: Processor,
                  model_kwargs) -> PreTrainedModel:
        if not isinstance(config, VLAConfig):
            raise ValueError(f'Expected VLAConfig, got: {type(config)}')
        load_dir = getattr(self, 'converted_model_dir', None) or model_dir
        if self.return_dummy_model:
            with torch.device('meta'):
                return Pi0VLAForActionPrediction(config)
        base_model_device_map = model_kwargs.get('device_map')
        base_model_max_memory = model_kwargs.get('max_memory')
        if load_dir != model_dir or PretrainedConfig.get_config_dict(load_dir)[0].get('model_type') == VLAConfig.model_type:
            model = Pi0VLAForActionPrediction.from_pretrained(
                load_dir, config=config, trust_remote_code=True, **model_kwargs)
        else:
            model = Pi0VLAForActionPrediction(config)
            model.initialize_from_base_vlm(model_dir, torch_dtype=self.torch_dtype)
        if self.torch_dtype not in {None, 'auto'}:
            if self.torch_dtype == torch.bfloat16:
                model.apply_openpi_precision_policy(torch.bfloat16)
            else:
                model = model.to(dtype=self.torch_dtype)
        if load_dir == model_dir and PretrainedConfig.get_config_dict(load_dir)[0].get('model_type') != VLAConfig.model_type:
            model = _apply_vla_device_map(model, base_model_device_map, max_memory=base_model_max_memory)
        return model


register_model(
    ModelMeta(
        MLLMModelType.vla,
        [],
        VLALoader,
        template=TemplateType.vla,
        architectures=['Pi0VLAForActionPrediction'],
        requires=['transformers>=5.3.0'],
        tags=['vision'],
    ))
