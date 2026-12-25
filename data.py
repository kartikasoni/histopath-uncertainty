"""Data loading.

Default: PathMNIST (MedMNIST v2), 9 tissue classes from colorectal cancer
histology patches (derived from NCT-CRC-HE-100K). It is downloaded
automatically on first use. Use --synthetic for a fast offline smoke test.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

CLASS_NAMES = [
    "adipose", "background", "debris", "lymphocytes", "mucus",
    "smooth muscle", "normal mucosa", "stroma", "tumor epithelium",
]


class _MedMNISTWrapper(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, int(np.asarray(y).squeeze())


def get_loaders(batch_size=128, synthetic=False, size=28, data_dir="data", num_workers=0):
    if synthetic:
        g = torch.Generator().manual_seed(0)

        def make(n):
            y = torch.randint(0, 9, (n,), generator=g)
            x = torch.randn(n, 3, size, size, generator=g) * 0.5
            # give each class a faint, learnable colour signature
            x += (y.float().view(-1, 1, 1, 1) / 9.0) * torch.tensor([1.0, -0.5, 0.5]).view(1, 3, 1, 1)
            return TensorDataset(x, y)

        tr, va, te = make(512), make(128), make(256)
    else:
        import os
        import medmnist
        from medmnist import INFO
        import torchvision.transforms as T

        os.makedirs(data_dir, exist_ok=True)
        info = INFO["pathmnist"]
        Cls = getattr(medmnist, info["python_class"])
        tf = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        kw = dict(transform=tf, download=True, root=data_dir, size=size)
        tr = _MedMNISTWrapper(Cls(split="train", **kw))
        va = _MedMNISTWrapper(Cls(split="val", **kw))
        te = _MedMNISTWrapper(Cls(split="test", **kw))

    mk = lambda d, s: DataLoader(d, batch_size=batch_size, shuffle=s, num_workers=num_workers)
    return mk(tr, True), mk(va, False), mk(te, False)
