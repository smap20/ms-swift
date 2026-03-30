import dataclasses
from typing import Callable, Optional

import torch

from megatron.core.optimizer import ChainedOptimizer, OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer


class Lion(torch.optim.AdamW):

    def __init__(
        self,
        params,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        exp_avg_dtype: torch.dtype | None = None,
    ):
        if lr <= 0.0:
            raise ValueError(f'Invalid learning rate: {lr}')
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f'Invalid betas: {betas}')
        self.exp_avg_dtype = exp_avg_dtype
        super().__init__(params, lr=lr, betas=betas, weight_decay=weight_decay)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            weight_decay = group['weight_decay']
            for param in group['params']:
                grad = getattr(param, 'decoupled_grad', None)
                if grad is None:
                    grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError('Lion does not support sparse gradients.')
                state = self.state[param]
                if len(state) == 0:
                    state_dtype = self.exp_avg_dtype or param.dtype
                    state['exp_avg'] = torch.zeros_like(param, dtype=state_dtype)
                exp_avg = state['exp_avg']
                grad_to_use = grad.detach() if grad.dtype == param.dtype else grad.to(param.dtype)
                # Reuse the gradient buffer as the update scratch to avoid a full-sized
                # temporary allocation during optimizer.step() on already memory-bound ranks.
                grad_to_use.mul_(1.0 - beta1).add_(exp_avg, alpha=beta1)
                if weight_decay != 0.0:
                    param.mul_(1.0 - lr * weight_decay)
                exp_avg.mul_((beta2 - beta1) / (1.0 - beta1)).add_(
                    grad_to_use, alpha=(1.0 - beta2) / (1.0 - beta1))
                grad_to_use.sign_()
                param.add_(grad_to_use, alpha=-lr)
        return loss


def _iter_leaf_optimizers(megatron_optimizer):
    if isinstance(megatron_optimizer, ChainedOptimizer):
        for optimizer in megatron_optimizer.chained_optimizers:
            yield from _iter_leaf_optimizers(optimizer)
        return
    yield megatron_optimizer


@torch.no_grad()
def initialize_lion_state(megatron_optimizer) -> None:
    for optimizer in _iter_leaf_optimizers(megatron_optimizer):
        base_optimizer = optimizer.optimizer
        if not isinstance(base_optimizer, Lion):
            continue
        for group in base_optimizer.param_groups:
            for param in group['params']:
                if param is None:
                    continue
                state = base_optimizer.state[param]
                if len(state) == 0:
                    state_dtype = base_optimizer.exp_avg_dtype or param.dtype
                    state['exp_avg'] = torch.zeros_like(param, dtype=state_dtype)


def _replace_inner_optimizer_with_lion(megatron_optimizer, config: OptimizerConfig) -> None:
    for optimizer in _iter_leaf_optimizers(megatron_optimizer):
        base_optimizer = optimizer.optimizer
        if base_optimizer is None:
            continue
        if isinstance(base_optimizer, HybridDeviceOptimizer):
            raise NotImplementedError('Megatron Lion does not support optimizer_cpu_offload yet.')
        exp_avg_dtype_override = getattr(config, '_lion_exp_avg_dtype_override', None)
        lion = Lion(
            base_optimizer.param_groups,
            lr=config.lr,
            betas=(config.adam_beta1, config.adam_beta2),
            weight_decay=config.weight_decay,
            exp_avg_dtype=exp_avg_dtype_override or getattr(config, 'exp_avg_dtype', None),
        )
        optimizer.optimizer = lion
        optimizer.init_state_fn = lambda *args, **kwargs: None
        optimizer.config = config
    if isinstance(megatron_optimizer, ChainedOptimizer):
        megatron_optimizer.config = config


def get_megatron_lion_optimizer(
    config: OptimizerConfig,
    model_chunks,
    no_weight_decay_cond: Optional[Callable] = None,
    scale_lr_cond: Optional[Callable] = None,
    lr_mult: float = 1.0,
    use_gloo_process_groups: bool = True,
    default_skip_embedding_weight_decay: bool = False,
    pg_collection=None,
    exp_avg_dtype_override: torch.dtype | None = None,
):
    if config.optimizer_cpu_offload:
        raise NotImplementedError('Megatron Lion does not support optimizer_cpu_offload yet.')

    # Reuse Megatron's sharding/mixed-precision path and swap the inner per-shard
    # optimizer from Adam to Lion once the wrapper has constructed sharded param groups.
    # DistributedOptimizer currently hard-checks for Adam-like optimizers during
    # construction, so we build through the Adam path first and then replace the
    # underlying optimizer on the already-sharded parameter groups.
    base_config = dataclasses.replace(config, optimizer='adam')
    megatron_optimizer = get_megatron_optimizer(
        base_config,
        model_chunks,
        no_weight_decay_cond=no_weight_decay_cond,
        scale_lr_cond=scale_lr_cond,
        lr_mult=lr_mult,
        use_gloo_process_groups=use_gloo_process_groups,
        default_skip_embedding_weight_decay=default_skip_embedding_weight_decay,
        pg_collection=pg_collection,
    )
    lion_config = config if config.use_precision_aware_optimizer else dataclasses.replace(config, optimizer='lion')
    lion_config._lion_exp_avg_dtype_override = exp_avg_dtype_override
    _replace_inner_optimizer_with_lion(megatron_optimizer, lion_config)
    return megatron_optimizer
