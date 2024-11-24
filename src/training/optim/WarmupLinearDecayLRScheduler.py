from torch.optim.lr_scheduler import LinearLR
from torch.optim.optimizer import Optimizer

from training.optim.GradualWarmupScheduler import GradualWarmupScheduler


class WarmupLinearDecayLRScheduler(GradualWarmupScheduler):
    def __init__(
            self, optimizer: Optimizer, warmup_iterations: int, max_iterations: int
    ):
        linear_decay_lr_scheduler = LinearLR(
            optimizer,
            start_factor=1,
            end_factor=0,
            total_iters=max_iterations - warmup_iterations,
        )
        super().__init__(
            optimizer,
            multiplier=1,
            total_epoch=warmup_iterations - 1,
            after_scheduler=linear_decay_lr_scheduler,
        )
