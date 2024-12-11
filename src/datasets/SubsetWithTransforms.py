from typing import List

from torch.utils.data import Subset
from torch.utils.data.dataset import T_co


class SubsetWithTransforms(Subset):
    def __init__(self, dataset, indices, transforms=None):
        super().__init__(dataset, indices)
        self.transforms = transforms

    def __getitem__(self, idx):
        x = super().__getitem__(idx)
        if self.transforms is not None:
            x = self.transforms(x)
        return x

    def __getitems__(self, indices: List[int]) -> List[T_co]:
        items = super().__getitems__(indices)
        if self.transforms is not None:
            items = [self.transforms(x) for x in items]
        return items
