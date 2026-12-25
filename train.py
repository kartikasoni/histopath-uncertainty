"""Train, calibrate (temperature scaling), estimate uncertainty (MC-dropout), explain (Grad-CAM).

Examples
  python train.py --epochs 10                 # full run on PathMNIST (downloads data on first run)
  python train.py --size 64 --epochs 15       # higher resolution
  python train.py --synthetic --epochs 2      # offline smoke test (fake data)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import CLASS_NAMES, get_loaders
from metrics import reliability_curve, selective_accuracy, summarize
from model import SmallCNN


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


@torch.no_grad()
def mc_dropout_probs(model, loader, device, T=1.0, passes=20):
    """Mean prediction and predictive entropy over stochastic forward passes."""
    model.eval()
    for m in model.modules():  # keep dropout on, batchnorm in eval mode
        if isinstance(m, nn.Dropout):
            m.train()
    all_p = []
    for _ in range(passes):
        ps = []
        for x, _ in loader:
            ps.append(F.softmax(model(x.to(device)) / T, dim=1).cpu())
        all_p.append(torch.cat(ps))
    mean_p = torch.stack(all_p).mean(0).numpy()
    entropy = -(mean_p * np.log(mean_p + 1e-12)).sum(1)
    return mean_p, entropy


def fit_temperature(logits, labels):
    """Learn a single scalar T on the validation set to calibrate confidence."""
    # Bounded grid search: robust when the model is (nearly) perfect on the validation
    # set, where unconstrained optimisation drives T to 0 and produces NaN.
    grid = torch.logspace(-1.0, 1.0, 200)  # T from 0.1 to 10
    with torch.no_grad():
        nll = torch.stack([F.cross_entropy(logits / t, labels) for t in grid])
    return float(grid[int(torch.argmin(nll))])


def gradcam(model, x, target, device):
    """Grad-CAM on the last conv block output."""
    model.eval()
    feats = {}
    h = model.features.register_forward_hook(lambda m, i, o: feats.setdefault("a", o))
    x = x.to(device).requires_grad_(True)
    out = model(x)
    h.remove()
    a = feats["a"]
    score = out[torch.arange(len(x)), target].sum()
    grads = torch.autograd.grad(score, a)[0]
    w = grads.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam - cam.amin((2, 3), keepdim=True)
    cam = cam / (cam.amax((2, 3), keepdim=True) + 1e-8)
    return cam.squeeze(1).detach().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=28, choices=[28, 64, 128, 224])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="use fake data (code check only)")
    ap.add_argument("--data-dir", default="data", help="where PathMNIST is stored / downloaded")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    print("device:", device)

    # Downloads PathMNIST into --data-dir on first use (see data.py)
    train_l, val_l, test_l = get_loaders(
        args.batch_size, args.synthetic, args.size, args.data_dir, args.num_workers
    )
    model = SmallCNN(n_classes=9).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        for x, y in tqdm(train_l, desc=f"epoch {ep + 1}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()
        vl, vy = predict_logits(model, val_l, device)
        vacc = (vl.argmax(1) == vy).float().mean().item()
        print(f"epoch {ep + 1}: val acc {vacc:.4f}")
        if vacc > best_val:
            best_val = vacc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(args.out, "model.pt"))

    # ---- calibration ----
    vl, vy = predict_logits(model, val_l, device)
    T = fit_temperature(vl, vy)
    tl, ty = predict_logits(model, test_l, device)
    ty_np = ty.numpy()
    p_raw = F.softmax(tl, 1).numpy()
    p_cal = F.softmax(tl / T, 1).numpy()

    # ---- uncertainty ----
    p_mc, ent = mc_dropout_probs(model, test_l, device, T=T)

    results = {
        "temperature": T,
        "test_uncalibrated": summarize(p_raw, ty_np),
        "test_temp_scaled": summarize(p_cal, ty_np),
        "test_mc_dropout": summarize(p_mc, ty_np),
        "selective_accuracy_by_keep_fraction": selective_accuracy(p_mc, ty_np, ent),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(4.5, 4.5))
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    for name, p in [("uncalibrated", p_raw), ("temperature scaled", p_cal)]:
        xs, ys = reliability_curve(p, ty_np)
        plt.plot(xs, ys, marker="o", label=name)
    plt.xlabel("confidence")
    plt.ylabel("accuracy")
    plt.legend()
    plt.title("Reliability diagram")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "reliability.png"), dpi=150)
    plt.close()

    # Grad-CAM on 8 test images, mixing correct and wrong predictions
    xs, ys = next(iter(test_l))
    xs, ys = xs[:8], ys[:8]
    with torch.no_grad():
        preds = model(xs.to(device)).argmax(1).cpu()
    cams = gradcam(model, xs.clone(), preds.to(device), device)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for i in range(8):
        img = (xs[i] * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1).numpy()
        axes[0, i].imshow(img)
        axes[0, i].set_title(f"true: {CLASS_NAMES[int(ys[i])]}\npred: {CLASS_NAMES[int(preds[i])]}", fontsize=7)
        axes[1, i].imshow(img)
        axes[1, i].imshow(cams[i].numpy(), cmap="jet", alpha=0.45)
        for r in range(2):
            axes[r, i].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "gradcam.png"), dpi=150)
    plt.close()
    print("saved results to", args.out)


if __name__ == "__main__":
    main()
