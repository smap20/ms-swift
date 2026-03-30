# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from ..base import Template
from ..constant import MLLMTemplateType
from ..register import TemplateMeta, register_template
from ..template_inputs import StdTemplateInputs


class VLATemplate(Template):
    placeholder_tokens = ['<image>']
    support_padding_free = False

    def _uses_qwen3_vl_backend(self) -> bool:
        return getattr(self.config, 'base_model_type', None) == 'qwen3_vl'

    def _get_image_keys(self) -> List[str]:
        image_keys = getattr(self.config, 'image_keys', None) or ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
        num_images = getattr(self.config, 'num_images', len(image_keys))
        if len(image_keys) < num_images:
            image_keys = list(image_keys) + [f'image_{i}' for i in range(len(image_keys), num_images)]
        return image_keys[:num_images]

    def _get_target_image_size(self) -> tuple[int, int]:
        size = getattr(self.processor.image_processor, 'size', None) or {}
        if isinstance(size, dict):
            height = size.get('height') or size.get('shortest_edge') or size.get('longest_edge') or 224
            width = size.get('width') or size.get('shortest_edge') or size.get('longest_edge') or 224
            return int(width), int(height)
        if isinstance(size, int):
            return size, size
        return 224, 224

    def _get_nested_observation(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        observation = inputs.extra_kwargs.get('observation')
        return observation if isinstance(observation, dict) else {}

    def _get_prompt_text(self, inputs: StdTemplateInputs) -> str:
        prompt_parts = []
        if inputs.system:
            prompt_parts.append(inputs.system)
        for message in inputs.messages:
            if message['role'] not in {'user', 'tool'}:
                continue
            content = message.get('content')
            if isinstance(content, str) and content:
                prompt_parts.append(content.replace('<image>', ' '))
        prompt = '\n'.join(prompt_parts).strip()
        return prompt.replace('_', ' ').replace('\n', ' ')

    def _tokenize_prompt(self, prompt: str) -> List[int]:
        input_ids = self.tokenizer(prompt, add_special_tokens=True, return_attention_mask=False)['input_ids']
        input_ids += self.tokenizer('\n', add_special_tokens=False, return_attention_mask=False)['input_ids']
        max_token_len = getattr(self.config, 'max_token_len', None)
        if max_token_len is not None:
            input_ids = input_ids[:max_token_len]
        return input_ids

    def _build_qwen3_vl_prompt(self, prompt: str, num_images: int) -> str:
        image_token = getattr(self.processor, 'image_token', '<|image_pad|>')
        vision_start_token = getattr(self.processor, 'vision_start_token', '<|vision_start|>')
        vision_end_token = getattr(self.processor, 'vision_end_token', '<|vision_end|>')
        prompt_parts = [f'{vision_start_token}{image_token}{vision_end_token}' for _ in range(num_images)]
        if prompt:
            prompt_parts.append(prompt)
        return '\n'.join(prompt_parts)

    def _load_camera_image(self, image: Any) -> Image.Image:
        if isinstance(image, Image.Image):
            return image
        return self._load_image(image, True)

    def _resolve_images(self, inputs: StdTemplateInputs) -> tuple[List[Image.Image], torch.Tensor]:
        extra_kwargs = inputs.extra_kwargs
        observation = self._get_nested_observation(inputs)
        observation_images = observation.get('images') if isinstance(observation.get('images'), dict) else {}
        explicit_masks = extra_kwargs.get('image_masks')
        if explicit_masks is None:
            explicit_masks = observation.get('image_masks')

        image_keys = self._get_image_keys()
        camera_images: Dict[str, Any] = {}

        if inputs.images:
            if len(inputs.images) == 1 and isinstance(inputs.images[0], dict):
                camera_images.update(inputs.images[0])
            else:
                for key, image in zip(image_keys, inputs.images):
                    camera_images[key] = image

        for key in image_keys:
            if key in observation_images:
                camera_images.setdefault(key, observation_images[key])
            if extra_kwargs.get(key) is not None:
                camera_images[key] = extra_kwargs[key]

        black_image = Image.new('RGB', self._get_target_image_size(), color=0)
        resolved_images: List[Image.Image] = []
        mask_values = []
        for idx, key in enumerate(image_keys):
            image = camera_images.get(key)
            has_image = image is not None
            if isinstance(explicit_masks, dict):
                mask = explicit_masks.get(key, has_image)
            elif isinstance(explicit_masks, (list, tuple)):
                mask = explicit_masks[idx] if idx < len(explicit_masks) else has_image
            else:
                mask = has_image
            resolved_images.append(self._load_camera_image(image) if has_image else black_image.copy())
            mask_values.append(bool(mask))

        return resolved_images, torch.tensor(mask_values, dtype=torch.bool)

    def _get_state_tensor(self, inputs: StdTemplateInputs) -> torch.Tensor:
        extra_kwargs = inputs.extra_kwargs
        observation = self._get_nested_observation(inputs)
        state = extra_kwargs.get('state')
        if state is None:
            state = observation.get('state')
        if state is None:
            raise ValueError('VLA template expects a `state` field in the row.')
        return torch.as_tensor(state, dtype=torch.float32)

    def _get_actions_tensor(self, inputs: StdTemplateInputs) -> Optional[torch.Tensor]:
        extra_kwargs = inputs.extra_kwargs
        actions = extra_kwargs.get('actions')
        if actions is None:
            actions = extra_kwargs.get('action')
        if actions is None:
            return None
        return torch.as_tensor(actions, dtype=torch.float32)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        prompt = self._get_prompt_text(inputs)
        input_ids = self._tokenize_prompt(prompt)
        images, image_masks = self._resolve_images(inputs)

        if self._uses_qwen3_vl_backend():
            processor_inputs = self.processor(
                images=images,
                text=[self._build_qwen3_vl_prompt(prompt, len(images))],
                return_tensors='pt',
            )
            encoded = {
                'input_ids': processor_inputs['input_ids'][0].tolist(),
                'labels': None,
                'loss_scale': None,
                'pixel_values': torch.as_tensor(processor_inputs['pixel_values']),
                'image_grid_thw': torch.as_tensor(processor_inputs['image_grid_thw']),
                'image_masks': image_masks,
                'state': self._get_state_tensor(inputs),
            }
            mm_token_type_ids = processor_inputs.get('mm_token_type_ids')
            if mm_token_type_ids is not None:
                encoded['token_type_ids'] = mm_token_type_ids[0].tolist()
            actions = self._get_actions_tensor(inputs)
            if actions is not None:
                encoded['actions'] = actions
            return encoded

        image_inputs = self.processor.image_processor(images=images, return_tensors='pt')
        pixel_values = torch.as_tensor(image_inputs['pixel_values'])
        if isinstance(self.model_info.torch_dtype, torch.dtype):
            pixel_values = pixel_values.to(self.model_info.torch_dtype)

        encoded = {
            'input_ids': input_ids,
            'labels': None,
            'loss_scale': None,
            'pixel_values': pixel_values,
            'image_masks': image_masks,
            'state': self._get_state_tensor(inputs),
        }

        actions = self._get_actions_tensor(inputs)
        if actions is not None:
            encoded['actions'] = actions
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._data_collator_mm_data(batch)

        image_masks = [torch.as_tensor(b['image_masks'], dtype=torch.bool) for b in batch if b.get('image_masks') is not None]
        if image_masks:
            res['image_masks'] = torch.stack(image_masks, dim=0)

        state = [torch.as_tensor(b['state'], dtype=torch.float32) for b in batch if b.get('state') is not None]
        if state:
            res['state'] = torch.stack(state, dim=0)

        actions = [torch.as_tensor(b['actions'], dtype=torch.float32) for b in batch if b.get('actions') is not None]
        if actions:
            res['actions'] = torch.stack(actions, dim=0)

        return res


register_template(
    TemplateMeta(
        MLLMTemplateType.vla,
        prefix=[],
        prompt=['{{QUERY}}\n'],
        chat_sep=None,
        suffix=[],
        template_cls=VLATemplate,
    ))
