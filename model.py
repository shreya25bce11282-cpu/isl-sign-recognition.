"""
model.py : the dataset and the ST-GCN network (needs PyTorch).

ST-GCN in one sentence: the body is a graph (points = nodes, bones = edges).
A "graph conv" lets every point look at its neighbours (hand joints talk to each other,
the hand talks to the wrist), a "temporal conv" looks at how that changes over time.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from skeleton import (normalize, resample, random_crop, augment, with_velocity,
                      build_adjacency)


class SignDataset(Dataset):
    def __init__(self, files, labels, face, T=64, train=False, seed=0):
        self.items = []
        for f in files:
            self.items.append(normalize(np.load(f), face))
        self.labels, self.T, self.train = labels, T, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        pts, mask = self.items[i]
        if self.train:                       # augmentation only for training
            pts, mask = random_crop(pts, mask, self.rng)
        pts, mask = resample(pts, mask, self.T)
        if self.train:
            pts = augment(pts, mask, self.rng)
        x = with_velocity(pts, mask)         # (T, V, 4)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()  # (4, T, V)
        return x, self.labels[i]


class GraphConv(nn.Module):
    def __init__(self, cin, cout, A):
        super().__init__()
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.edge_weight = nn.Parameter(torch.ones_like(self.A))   # learns which bones matter
        self.conv = nn.Conv2d(cin, cout, 1)

    def forward(self, x):                    # x: (N, C, T, V)
        x = self.conv(x)
        return torch.einsum("nctv,vw->nctw", x, self.A * self.edge_weight)


class STBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, dropout=0.2):
        super().__init__()
        self.gcn = GraphConv(cin, cout, A)
        self.bn = nn.BatchNorm2d(cout)
        self.tcn = nn.Sequential(
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(cout),
            nn.Dropout(dropout),
        )
        if cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU()

    def forward(self, x):
        r = self.res(x)
        x = self.relu(self.bn(self.gcn(x)))
        x = self.tcn(x)
        return self.relu(x + r)


class STGCN(nn.Module):
    def __init__(self, n_classes, face, width=64, in_ch=4, dropout=0.3):
        super().__init__()
        A = build_adjacency(face)
        V = A.shape[0]
        self.data_bn = nn.BatchNorm1d(in_ch * V)
        w = width
        cfg = [(in_ch, w, 1), (w, w, 1), (w, 2 * w, 2), (2 * w, 2 * w, 1),
               (2 * w, 4 * w, 2), (4 * w, 4 * w, 1)]
        self.blocks = nn.ModuleList([STBlock(a, b, A, s) for a, b, s in cfg])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * w, n_classes)

    def forward(self, x):                    # x: (N, C, T, V)
        N, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).reshape(N, V * C, T)
        x = self.data_bn(x)
        x = x.reshape(N, V, C, T).permute(0, 2, 3, 1)
        for b in self.blocks:
            x = b(x)
        x = x.mean(dim=(2, 3))               # average over time and points
        return self.fc(self.drop(x))


# ------------------------------------------------------------ helpers for evaluate / demo
def clip_to_tensor(raw, face, T=64):
    """raw skeleton clip (frames, 105, 2) -> tensor (1, 4, T, V) ready for the model."""
    pts, mask = normalize(raw, face)
    pts, mask = resample(pts, mask, T)
    x = with_velocity(pts, mask)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float().unsqueeze(0)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = STGCN(len(ck["classes"]), ck["face"], ck["width"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck
