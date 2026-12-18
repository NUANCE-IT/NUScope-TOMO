"""U-Net segmentation trained from sparse annotations (scribbles).

Sparse scribbles alone make a U-Net memorise the few labelled pixels (they
sit inside regions, never on boundaries). So by default the scribbles first
train the random forest, whose confident predictions on a set of slices
become dense, probability-weighted pseudo-labels for the U-Net
(distillation); the network then adds the spatial context the per-pixel
forest lacks. With ``pseudo_labels=False`` the loss uses scribbled pixels only. Training patches are
centred on annotated pixels; flips/rotations and brightness jitter augment
them. Inference runs slice by slice over the whole stack.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..core.registry import op
from ..core.volume import Volume
from ..segment.classifier import auto_annotations, scribbles_from_json
from .unet import UNet2D, device, predict_slices


def pseudo_label(image: Volume, annotations: Volume, classes: int, n_slices: int = 12,
                 confidence: float = 0.6) -> tuple[Volume, np.ndarray]:
    """Dense RF pseudo-labels (0 where unsure) and per-pixel weights on n slices."""
    from ..segment.classifier import PixelClassifier
    clf = PixelClassifier(n_estimators=60).fit(image, annotations)
    zs = np.unique(np.linspace(0, image.shape[0] - 1, n_slices).astype(int))
    lab = np.zeros(image.shape, np.uint8)
    wts = np.zeros(image.shape, np.float32)
    for z in zs:
        pr = clf.predict_slice(image.get_slice(0, int(z)), proba=True)
        c = clf.rf.classes_[np.argmax(pr, -1)]
        pm = pr.max(-1)
        keep = pm >= confidence
        lab[z][keep] = c[keep]
        wts[z] = np.where(keep, pm, 0)
    ann = np.asarray(annotations.data)
    has = ann > 0  # the user's own strokes always win, at full weight
    lab[has], wts[has] = ann[has], 1.0
    return image.derive(lab, kind="labels"), wts


def _stack(image: Volume, z: int, context: int) -> np.ndarray:
    """(2*context+1, H, W) slices centred on z (edge-clamped)."""
    n = image.shape[0]
    return np.stack([image.get_slice(0, int(np.clip(z + d, 0, n - 1)))
                     for d in range(-context, context + 1)]).astype(np.float32)


def load_unet(path, classes: Optional[int] = None):
    """Load a saved U-Net checkpoint → (model, info, class_names).

    With ``classes`` different from the saved model, the output layer is
    replaced (new classes start untrained) and everything else is kept.
    """
    try:  # weights_only: tensors and plain values only, so a checkpoint cannot run code
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise ValueError(
            f"{Path(path).name} is not a NUScope-TOMO U-Net checkpoint that can be opened "
            f"safely ({str(e).splitlines()[0]}). Only weights and plain settings are read; "
            f"a file that needs more than that is refused.") from e
    if not isinstance(ck, dict) or not isinstance(ck.get("info"), dict) \
            or not isinstance(ck.get("state"), dict):
        raise ValueError(f"{Path(path).name} is not a NUScope-TOMO U-Net checkpoint")
    info = ck["info"]
    state = ck["state"]
    saved = state["head.weight"].shape[0]
    cin = state["down.0.0.weight"].shape[1]
    model = UNet2D(cin, classes or saved, base=32, depth=4)
    if classes and classes != saved:
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
    model.load_state_dict(state, strict=False)
    return model, info, ck.get("classes")


def train_unet(image: Volume, annotations: Volume, classes: int, steps: int = 2000,
               patch: int = 128, batch: int = 16, lr: float = 1e-3, seed: int = 0,
               weights: Optional[np.ndarray] = None, context: int = 1,
               model: Optional[torch.nn.Module] = None, freeze_encoder: bool = False):
    """Train a U-Net, or continue training ``model`` (fine-tuning) when given."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = device()
    ann = annotations.data
    zs = [int(z) for z in np.flatnonzero(np.asarray((ann > 0).any(axis=(1, 2))))]
    imgs = {z: _stack(image, z, context) for z in zs}
    labs = {z: np.asarray(ann[z]).astype(np.int64) for z in zs}
    pw = {z: (weights[z] if weights is not None else (labs[z] > 0).astype(np.float32))
          for z in zs}
    mu, sd = _standardise(image)  # same statistics as when the saved model is applied
    coords = [(z, y, x) for z in zs for y, x in np.argwhere(labs[z] > 0)[::97]]
    h, w = image.shape[1:]
    half = patch // 2

    def get_batch():
        C = 2 * context + 1
        X = np.empty((batch, C, patch, patch), np.float32)
        Y = np.zeros((batch, patch, patch), np.int64)  # 0 = unlabelled (ignored)
        Wt = np.zeros((batch, patch, patch), np.float32)
        for i in range(batch):
            z, y, x = coords[rng.integers(len(coords))]
            y0 = int(np.clip(y - half + rng.integers(-half // 2, half // 2 + 1), 0, h - patch))
            x0 = int(np.clip(x - half + rng.integers(-half // 2, half // 2 + 1), 0, w - patch))
            im = (imgs[z][:, y0:y0 + patch, x0:x0 + patch] - mu) / sd
            lb = labs[z][y0:y0 + patch, x0:x0 + patch]
            wt = pw[z][y0:y0 + patch, x0:x0 + patch]
            k = rng.integers(4)
            im, lb, wt = np.rot90(im, k, (1, 2)), np.rot90(lb, k), np.rot90(wt, k)
            if rng.random() < 0.5:
                im, lb, wt = im[:, :, ::-1], lb[:, ::-1], wt[:, ::-1]
            if rng.random() < 0.5:  # milling direction is symmetric for context
                im = im[::-1]
            X[i] = im * rng.uniform(0.9, 1.1) + rng.normal(0, 0.05)
            Y[i], Wt[i] = lb, wt
        return (torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev),
                torch.from_numpy(Wt).to(dev))

    fine_tune = model is not None
    if model is None:
        model = UNet2D(2 * context + 1, classes, base=32, depth=4)
    model = model.to(dev)
    for p in model.down.parameters():  # encoder: keep what it learned, adapt the decoder
        p.requires_grad = not (fine_tune and freeze_encoder)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    counts = np.bincount(np.concatenate([labs[z].ravel() for z in zs]), minlength=classes + 1)[1:]
    wts = torch.tensor(counts.sum() / np.maximum(counts, 1) / classes, dtype=torch.float32,
                       device=dev)
    t0, hist = time.time(), []
    model.train()
    for it in range(steps):
        X, Y, Wt = get_batch()
        logits = model(X)
        per_px = F.cross_entropy(logits, (Y - 1).clamp(min=0), weight=wts, reduction="none")
        loss = (per_px * Wt).sum() / Wt.sum().clamp(min=1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append(loss.item())
    info = {"steps": steps, "seconds": round(time.time() - t0, 1), "device": str(dev),
            "context_slices": context,
            "final_loss": float(np.mean(hist[-100:])), "train_slices": zs,
            "annotated_pixels": int(counts.sum()), "mean": mu, "std": sd,
            "fine_tuned": fine_tune, "frozen_encoder": bool(fine_tune and freeze_encoder),
            "lr": lr}
    return model, info, hist


@op("segment.unet", inputs=("volume", "annotations"))
def unet_segment(volume: Volume, annotations: Optional[Volume] = None,
                 scribbles: Optional[str] = None, classes: Optional[int] = None,
                 class_names: Optional[dict] = None,
                 bands: Optional[Sequence[Sequence[float]]] = None, n_slices: int = 10,
                 steps: Optional[int] = None, pseudo_labels: bool = True, context: int = 1,
                 model_path: Optional[str] = None, init_model: Optional[str] = None,
                 lr: Optional[float] = None, freeze_encoder: bool = False) -> dict:
    """Deep-learning (U-Net) segmentation trained from sparse scribbles.

    With ``init_model`` (a saved .pt) training continues from that model
    (fine-tuning: by default 500 steps at a third of the learning rate,
    optionally with the encoder frozen), or, without new annotations, the saved
    model is simply applied. Each volume is standardised with its own mean and
    spread, so brightness differences between datasets are absorbed.
    """
    from ..segment.classifier import model_digest

    if annotations is None and scribbles:
        annotations = volume.derive(scribbles_from_json(scribbles, volume.shape), kind="labels")
    classes_arg, classes = classes, classes or 3
    hist: list = []
    parent = None
    if init_model:
        parent = {"path": str(init_model), "sha256": model_digest(init_model)}
        model, prev, saved_names = load_unet(init_model)
        context = int(prev.get("context_slices", context))
        class_names = class_names or saved_names
        saved = model.head.out_channels
        classes = saved
        if annotations is not None:  # new classes in the annotations get a new output layer
            classes = classes_arg or max(saved, int(np.asarray(annotations.data.max())))
            if classes != saved:
                model.head = torch.nn.Conv2d(model.head.in_channels, classes, 1)
        lineage = [*prev.get("lineage", []), {k: prev.get(k) for k in
                                              ("steps", "train_slices", "fine_tuned")}]
    if init_model and annotations is None:  # apply only
        info = {**prev, "applied_from": parent}
        model = model.to(device())
        mu, sd = _standardise(volume)
    else:
        if annotations is None:
            annotations = auto_annotations(volume, classes=classes, bands=bands,
                                           n_slices=n_slices)
        weights = None
        if pseudo_labels:
            annotations, weights = pseudo_label(volume, annotations, classes)
        model, info, hist = train_unet(
            volume, annotations, classes, steps=steps or (500 if init_model else 2000),
            weights=weights, context=context, model=model if init_model else None,
            lr=lr or (3e-4 if init_model else 1e-3), freeze_encoder=freeze_encoder)
        info["pseudo_labels"] = pseudo_labels
        if init_model:
            info["parent_model"], info["lineage"] = parent, lineage
        mu, sd = info["mean"], info["std"]
    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "info": info, "classes": class_names},
                   model_path)

    def block(b, block_info=None):
        z0, z1 = block_info[0]["array-location"][0]
        stacks = np.stack([_stack(volume, z, context) for z in range(z0, z1)])
        logits = predict_slices(model, (stacks - mu) / sd)
        return (np.argmax(logits, 1) + 1).astype(np.uint8)

    lab = volume.data.rechunk((16, -1, -1)).map_blocks(block, dtype=np.uint8)
    names = {i: f"class_{i}" for i in range(1, classes + 1)}
    names.update({int(k): v for k, v in (class_names or {}).items()})
    out = volume.derive(lab, name=f"{volume.name}_unet", kind="labels",
                        classes={str(k): v for k, v in names.items()},
                        classifier={"type": "unet", **{k: v for k, v in info.items()
                                                       if k not in ("mean", "std")}})
    res = {"volume": out}
    if hist:
        res["training"] = pd.DataFrame({"step": np.arange(len(hist)), "loss": hist})
    return res


def _standardise(volume: Volume) -> tuple[float, float]:
    zs = np.linspace(0, volume.shape[0] - 1, min(12, volume.shape[0])).astype(int)
    pix = np.concatenate([volume.get_slice(0, int(z)).ravel()[::17] for z in zs]).astype(np.float32)
    return float(pix.mean()), float(pix.std() + 1e-6)


__all__ = ["train_unet", "unet_segment", "load_unet"]
