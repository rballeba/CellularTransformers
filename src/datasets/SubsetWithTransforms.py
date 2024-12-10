from torch.utils.data import Subset


class SubsetWithTransforms(Subset):
    def __init__(self, dataset, indices, transforms=None):
        super().__init__(dataset, indices)
        self.transforms = transforms

    def __getitem__(self, idx):
        x = super().__getitem__(idx)
        if self.transforms is not None:
            x = self.transforms(x)
        return x
