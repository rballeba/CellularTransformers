from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.optimizer import Optimizer

from training.optim.GradualWarmupScheduler import GradualWarmupScheduler


class WarmupCosineAnnealingLRScheduler(GradualWarmupScheduler):
    def __init__(
            self, optimizer: Optimizer, warmup_iterations: int, max_iterations: int
    ):
        cosine_annealing_scheduler = CosineAnnealingLR(
            optimizer, T_max=max_iterations - warmup_iterations
        )
        super().__init__(
            optimizer,
            multiplier=1,
            total_epoch=warmup_iterations - 1,
            after_scheduler=cosine_annealing_scheduler,
        )
