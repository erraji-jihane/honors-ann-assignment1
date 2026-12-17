import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets


REGS = {
    "none": (0.0, 0.0),
    "dropout": (0.5, 0.0),
    "l2": (0.0, 5e-4),
    "both": (0.5, 5e-4),
}

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def to_tensor(x_uint8, device):
    x = x_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)


def load_cifar(root, n_per_class, device):
    tr = datasets.CIFAR10(root, train=True, download=True)
    te = datasets.CIFAR10(root, train=False, download=True)

    x_tr, y_tr = np.asarray(tr.data), np.asarray(tr.targets)
    x_te, y_te = np.asarray(te.data), np.asarray(te.targets)

    rng = np.random.RandomState(1234)
    idx = np.concatenate([
        rng.permutation(np.where(y_tr == c)[0])[:n_per_class]
        for c in range(10)
    ])
    x_tr = x_tr[idx]
    y_tr = y_tr[idx]

    return (
        to_tensor(x_tr, device),
        y_tr,
        to_tensor(x_te, device),
        torch.from_numpy(y_te).to(device),
    )


def corrupt_labels(y, p, seed):
    rng = np.random.RandomState(seed)
    y = y.copy()

    mask = rng.rand(len(y)) < p
    y[mask] = rng.randint(0, 10, mask.sum())

    return y


class Net(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


@torch.no_grad()
def predict(model, X, y, bs=1000):
    model.eval()
    total = 0.0
    preds = []

    for i in range(0, len(X), bs):
        out = model(X[i:i + bs])
        total += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        preds.append(out.argmax(1))

    return total / len(X), torch.cat(preds)


def run_one(data, p, reg, seed, args, device):
    x_tr, y_clean, x_te, y_te = data
    dropout, wd = REGS[reg]

    torch.manual_seed(seed)
    np.random.seed(seed)

    y_noisy = corrupt_labels(y_clean, p, seed)
    changed = y_noisy != y_clean
    y_noisy_t = torch.from_numpy(y_noisy).to(device)
    changed_t = torch.from_numpy(changed).to(device)

    model = Net(dropout).to(device)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=wd
    )

    hist = {
        "train_loss": [],
        "train_acc": [],
        "train_acc_corrupted": [],
        "test_loss": [],
        "test_acc": [],
    }
    n = len(x_tr)

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)

        for i in range(0, n, args.bs):
            b = perm[i:i + args.bs]
            loss = F.cross_entropy(model(x_tr[b]), y_noisy_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

        tr_loss, tr_pred = predict(model, x_tr, y_noisy_t)
        te_loss, te_pred = predict(model, x_te, y_te)

        correct = tr_pred == y_noisy_t
        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(correct.float().mean().item())
        hist["train_acc_corrupted"].append(
            correct[changed_t].float().mean().item() if changed.any() else None
        )
        hist["test_loss"].append(te_loss)
        hist["test_acc"].append((te_pred == y_te).float().mean().item())

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  ep {epoch+1:3d} | train loss {tr_loss:.3f}"
                f" acc {hist['train_acc'][-1]:.3f}"
                f" | test acc {hist['test_acc'][-1]:.3f}",
                flush=True
            )

    return {
        "p": p,
        "reg": reg,
        "seed": seed,
        "dropout": dropout,
        "weight_decay": wd,
        "epochs": args.epochs,
        "n_train": n,
        "history": hist,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-per-class", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--probs", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--regs", nargs="+", default=list(REGS), choices=list(REGS))
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--quick", action="store_true", help="tiny sanity-check run")
    args = ap.parse_args()

    if args.quick:
        args.n_per_class = 200
        args.epochs = 15
        args.seeds = 1
        # keep sanity-check results apart from real ones
        if args.out == "results":
            args.out = "results_quick"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    os.makedirs(args.out, exist_ok=True)

    data = load_cifar(args.root, args.n_per_class, device)
    print("train subset:", len(data[0]), "test:", len(data[2]))

    for seed in range(args.seeds):
        for reg in args.regs:
            for p in args.probs:
                path = os.path.join(args.out, f"p{p}_{reg}_s{seed}.json")
                if os.path.exists(path):
                    with open(path) as f:
                        old = json.load(f)
                    # only reuse a result made with the same settings
                    if (old["epochs"], old["n_train"]) == (args.epochs, len(data[0])):
                        print("skip", path)
                        continue

                print(f"\n=== p={p} reg={reg} seed={seed} ===", flush=True)
                t0 = time.time()
                res = run_one(data, p, reg, seed, args, device)

                with open(path, "w") as f:
                    json.dump(res, f)

                print(f"  done in {time.time() - t0:.0f}s -> {path}")


if __name__ == "__main__":
    main()
