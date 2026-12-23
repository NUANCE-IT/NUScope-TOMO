"""SAM2 (Segment Anything 2) for slice stacks: click to select, carry through the stack.

The slices of a FIB-SEM stack are treated as the frames of a video, so SAM2's
memory follows an object from slice to slice. Optional dependency::

    pip install "nuscope-tomo[sam]"          # the sam2 package (needs torch)
    nuscope-tomo get-model sam2-tiny         # weights, ~156 MB, into ~/.cache/nuscope-tomo/sam2

* ``sam_slice``    – mask on one slice from clicks (Studio preview)
* ``segment.sam``  – clicks on one or more slices → objects through the stack
* ``segment.sam_auto`` – one click: every object SAM2 finds on a key slice,
  followed through the stack

Prompts are ``{"z": int, "points": [[y, x], ...], "labels": [1, 0, ...],
"object": int, "class": int}`` (label 1 = inside, 0 = outside; ``class`` is
optional and groups objects into phases). Pixels are never modified: SAM2 sees a
contrast-stretched copy (1st–99.5th percentile of the whole volume).
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence
from unittest import mock

import numpy as np

from ..core.registry import op
from ..core.volume import Volume

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
MODELS = {  # name: (checkpoint, config, approximate size)
    "tiny": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml", "156 MB"),
    "small": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml", "184 MB"),
    "base_plus": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml", "324 MB"),
    "large": ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml", "898 MB"),
}
_CACHE: dict = {}
_LOCK = threading.RLock()   # models are shared and keep state: one request at a time


def model_dir() -> Path:
    return Path(os.environ.get("NUSCOPE_SAM2_DIR", Path.home() / ".cache" / "nuscope-tomo" / "sam2"))


def checkpoint(model: str = "tiny") -> Path:
    if model not in MODELS:
        raise ValueError(f"SAM2 model must be one of {', '.join(MODELS)}")
    p = model_dir() / MODELS[model][0]
    if not p.exists():
        raise FileNotFoundError(
            f"SAM2 weights not found ({p}). Download them once with: "
            f"nuscope-tomo get-model sam2-{model}   ({MODELS[model][2]})")
    return p


def download(model: str = "tiny") -> Path:
    """Fetch SAM2.1 weights from Meta's server (user-initiated)."""
    import urllib.request
    name = MODELS[model][0]
    dst = model_dir() / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(BASE_URL + name, tmp)
    tmp.rename(dst)
    return dst


def _device(device: Optional[str] = None):
    import torch
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sam(model: str, kind: str, device: Optional[str] = None):
    """Cached SAM2 model: kind = 'image' (predictor), 'video' or 'auto' (mask generator)."""
    key = (model, kind, str(device))
    if key not in _CACHE:
        try:
            from sam2.build_sam import build_sam2, build_sam2_video_predictor
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError('SAM2 needs: pip install "nuscope-tomo[sam]"') from e
        ckpt, cfg = str(checkpoint(model)), MODELS[model][1]
        dev = _device(device)
        if kind == "video":
            _CACHE[key] = build_sam2_video_predictor(cfg, ckpt, device=dev)
        else:
            base = build_sam2(cfg, ckpt, device=dev)
            if kind == "image":
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                _CACHE[key] = SAM2ImagePredictor(base)
            else:
                from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
                _CACHE[key] = SAM2AutomaticMaskGenerator(
                    base, points_per_side=24, pred_iou_thresh=0.8, stability_score_thresh=0.9,
                    min_mask_region_area=20)
    return _CACHE[key]


# ------------------------------------------------------------------ frames
def _contrast(volume: Volume) -> tuple[float, float]:
    """Contrast window from the whole volume (same for every slice, so tracking is stable)."""
    if "_sam_window" in volume.meta:
        return tuple(volume.meta["_sam_window"])
    zs = np.linspace(0, volume.shape[0] - 1, min(16, volume.shape[0])).astype(int)
    pix = np.concatenate([volume.get_slice(0, int(z)).ravel()[::13] for z in zs]).astype(np.float32)
    lo, hi = np.percentile(pix, [1, 99.5])
    return float(lo), float(max(hi, lo + 1e-6))


def _rgb8(sl: np.ndarray, win) -> np.ndarray:
    lo, hi = win
    g = np.clip((sl.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)


class _Frames:
    """Slices z0..z1 as SAM2 video frames, prepared when SAM2 asks for them."""

    def __init__(self, volume: Volume, z0: int, z1: int, size: int, win):
        import torch
        self.v, self.z0, self.n, self.size, self.win = volume, z0, z1 - z0, size, win
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch
        import torch.nn.functional as F
        g = _rgb8(self.v.get_slice(0, self.z0 + int(i)), self.win)
        t = torch.from_numpy(g).permute(2, 0, 1).float()[None] / 255.0
        t = F.interpolate(t, size=(self.size, self.size), mode="bilinear", align_corners=False)[0]
        return (t - self.mean) / self.std


@contextmanager
def _frames_from(frames: _Frames, h: int, w: int):
    import sam2.sam2_video_predictor as svp
    with mock.patch.object(svp, "load_video_frames", lambda **kw: (frames, h, w)):
        yield


# ------------------------------------------------------------------ one slice
def sam_slice(volume: Volume, z: int, points: Sequence[Sequence[float]],
              labels: Optional[Sequence[int]] = None, box: Optional[Sequence[float]] = None,
              model: str = "tiny", device: Optional[str] = None) -> tuple[np.ndarray, float]:
    """Mask on slice ``z`` from clicks ``points`` ([[y, x], ...]); returns (mask, score)."""
    pts = np.ascontiguousarray(np.asarray(points, float).reshape(-1, 2)[:, ::-1]) if len(points) else None
    lab = np.asarray(labels if labels is not None else [1] * len(points), int) if len(points) else None
    with _LOCK:
        pred = _sam(model, "image", device)
        seen = getattr(pred, "_nuscope_slice", None)     # the volume itself, so it cannot be
        if seen is None or seen[0] is not volume or seen[1] != int(z):   # mistaken for another
            pred._nuscope_slice = None
            pred.set_image(_rgb8(volume.get_slice(0, int(z)), _contrast(volume)))
            pred._nuscope_slice = (volume, int(z))
        masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab,
                                        box=None if box is None else np.asarray(box, float),
                                        multimask_output=len(points) == 1 and box is None)
    k = int(np.argmax(scores))
    return masks[k].astype(bool), float(scores[k])


# ------------------------------------------------------------------ through the stack
def _track(volume: Volume, seeds: list[dict], z_range, model, device, offload,
           min_overlap: float = 0.5, min_area: int = 4) -> tuple:
    """seeds: [{z, object, points/labels or mask}] → (labels uint16 array for z0..z1, z0)."""
    import torch
    n = volume.shape[0]
    zs = [int(s["z"]) for s in seeds]
    z0, z1 = (0, n) if z_range is None else (max(0, int(z_range[0])), min(n, int(z_range[1])))
    if not all(z0 <= z < z1 for z in zs):
        raise ValueError(f"Prompt slices {sorted(set(zs))} are outside z_range {z0}..{z1}")
    pred = _sam(model, "video", device)
    h, w = volume.shape[1:]
    frames = _Frames(volume, z0, z1, pred.image_size, _contrast(volume))
    best = np.full((z1 - z0, h, w), -np.inf, np.float16)   # strongest logit so far (overlaps)
    out = np.zeros((z1 - z0, h, w), np.uint16)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if pred.device.type == "cuda" \
        else torch.inference_mode()
    # Each object is tracked on its own, from its prompted slices outwards, and only while it
    # stays continuous in 3D: its mask must keep overlapping the previous slice's mask. SAM2
    # was built for videos, where objects persist; in a stack, once an object ends it would
    # jump to a look-alike neighbour. Stopping there also keeps the cost proportional to each
    # object's own extent rather than to the height of the stack.
    by_obj: dict[int, list] = {}
    for s in seeds:
        by_obj.setdefault(int(s["object"]), []).append(s)
    with _frames_from(frames, h, w), torch.inference_mode(), ctx:
        state = pred.init_state(video_path="<volume>", offload_video_to_cpu=True,
                                offload_state_to_cpu=offload)
        for oid, obj_seeds in by_obj.items():
            pred.reset_state(state)
            for s in obj_seeds:
                if "mask" in s:
                    pred.add_new_mask(state, frame_idx=s["z"] - z0, obj_id=oid,
                                      mask=np.asarray(s["mask"], bool))
                else:
                    pts = np.ascontiguousarray(
                        np.asarray(s["points"], np.float32).reshape(-1, 2)[:, ::-1])
                    pred.add_new_points_or_box(state, frame_idx=s["z"] - z0, obj_id=oid,
                                               points=pts, labels=np.asarray(
                                                   s.get("labels", [1] * len(pts)), np.int32))
            pz = sorted({int(s["z"]) - z0 for s in obj_seeds})
            for reverse, start in ((False, pz[0]), (True, pz[-1])):
                prev, alive = None, False
                for fi, _, logits in pred.propagate_in_video(state, start_frame_idx=start,
                                                             reverse=reverse):
                    m = logits[0, 0].float().cpu().numpy()
                    mask = m > 0
                    if fi in pz:
                        alive = True
                    elif alive:
                        a = int(mask.sum())
                        ov = (mask & prev).sum() / max(min(a, int(prev.sum())), 1)
                        alive = a >= min_area and ov >= min_overlap
                    if not alive:
                        if (fi < pz[0]) if reverse else (fi > pz[-1]):
                            break             # ended, and no later prompt to pick it up again
                        continue
                    prev = mask
                    take = mask & (m > best[fi].astype(np.float32))
                    out[fi][take] = oid
                    best[fi][take] = m[take]
        pred.reset_state(state)
    return out, z0


def _to_volume(volume: Volume, lab: np.ndarray, z0: int, classes: dict, kind_name: str,
               model: str, extra: dict) -> Volume:
    full = np.zeros(volume.shape, lab.dtype)
    full[z0:z0 + lab.shape[0]] = lab
    if classes:  # map object ids to classes
        lut = np.zeros(int(full.max()) + 1, np.uint8)
        for oid, c in classes.items():
            if oid < len(lut):
                lut[oid] = c
        full = lut[full]
    elif full.max() < 256:
        full = full.astype(np.uint8)
    return volume.derive(full, name=f"{volume.name}_{kind_name}", kind="labels",
                         segmenter={"type": kind_name, "model": f"SAM2.1 {model}", **extra})


@op("segment.sam", inputs=("volume",))
def sam_segment(volume: Volume, prompts: Sequence[dict] = (), z_range: Optional[Sequence[int]] = None,
                model: str = "tiny", class_names: Optional[dict] = None,
                device: Optional[str] = None, offload_state: bool = False) -> Volume:
    """Click objects on a few slices; SAM2 follows them through the stack."""
    if not prompts:
        raise ValueError("Give prompts: clicks on at least one slice")
    seeds, classes = {}, {}
    for i, p in enumerate(prompts, 1):
        oid = int(p.get("object", i))
        s = seeds.setdefault((int(p["z"]), oid), {"z": int(p["z"]), "object": oid,
                                                  "points": [], "labels": []})
        s["points"] += [list(q) for q in p["points"]]
        s["labels"] += list(p.get("labels", [1] * len(p["points"])))
        if "class" in p:
            classes[oid] = int(p["class"])
    with _LOCK:
        lab, z0 = _track(volume, list(seeds.values()), z_range, model, device, offload_state)
    out = _to_volume(volume, lab, z0, classes, "sam", model,
                     {"prompts": len(prompts), "objects": len({k[1] for k in seeds}),
                      "z_range": [z0, z0 + lab.shape[0]]})
    if class_names:
        out.meta["classes"] = {str(k): v for k, v in class_names.items()}
    return out


@op("segment.sam_auto", inputs=("volume",))
def sam_auto(volume: Volume, z: Optional[int] = None, z_range: Optional[Sequence[int]] = None,
             min_area_px: int = 30, max_area_fraction: float = 0.25, max_objects: int = 64,
             model: str = "tiny", device: Optional[str] = None) -> dict:
    """One click: SAM2 finds the objects on a key slice and follows each through the stack."""
    import pandas as pd
    z = volume.shape[0] // 2 if z is None else int(z)
    with _LOCK:
        found = _sam(model, "auto", device).generate(
            _rgb8(volume.get_slice(0, z), _contrast(volume)))
    h, w = volume.shape[1:]
    keep = [m for m in found if min_area_px <= m["area"] <= max_area_fraction * h * w]
    keep.sort(key=lambda m: -m["predicted_iou"] * m["stability_score"])
    keep = keep[:max_objects]
    if not keep:
        raise ValueError(f"SAM2 found no objects on slice {z} between {min_area_px} px and "
                         f"{max_area_fraction:.0%} of the slice")
    seeds, taken = [], np.zeros((h, w), bool)
    for m in keep:  # no overlaps on the key slice: better-scored masks win
        mask = m["segmentation"] & ~taken
        if mask.sum() >= min_area_px:
            seeds.append({"z": z, "object": len(seeds) + 1, "mask": mask})
            taken |= mask
    with _LOCK:
        lab, z0 = _track(volume, seeds, z_range, model, device, False)
    vol = _to_volume(volume, lab, z0, {}, "sam_auto", model,
                     {"key_slice": z, "objects": len(seeds), "z_range": [z0, z0 + lab.shape[0]]})
    table = pd.DataFrame([{"object": s["object"], "key_slice_area_px": int(s["mask"].sum()),
                           "slices": int(((lab == s["object"]).reshape(lab.shape[0], -1)
                                          .any(1)).sum())} for s in seeds])
    return {"volume": vol, "objects": table}


__all__ = ["MODELS", "checkpoint", "download", "model_dir", "sam_auto", "sam_segment", "sam_slice"]
