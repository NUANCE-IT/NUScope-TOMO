"""One-click phase segmentation: no strokes to paint, no number of phases to give.

1. **Count the phases, if the data allow it.** Grey levels are collected from flat
   areas only (blurred edges between phases would fill the gaps) and each clear
   peak of their distribution is a phase.
2. **If there is no clear gap, say so.** Orientation (channelling) contrast or
   uneven illumination can spread one material over many grey levels; then no
   grey-level method can count phases. The volume is split into
   ``fallback_phases`` grey levels by multi-Otsu and the result is marked
   ``phase_count_confident = False``: check it, or give ``phases``.
3. **Train the usual random forest** on confident cores of each grey band, segment
   every slice and remove isolated voxels.

The phases are grey-level phases, numbered dark to bright. Correct shading first
(``preprocess.flatten_shading``): a brightness gradient looks like extra phases.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ..core.registry import op
from ..core.volume import Volume

NAMES = {2: ["dark phase", "bright phase"], 3: ["dark phase", "grey phase", "bright phase"],
         4: ["dark phase", "dark-grey phase", "light-grey phase", "bright phase"]}


def _slices(volume: Volume, n: int) -> list[int]:
    return sorted({int(z) for z in np.linspace(0, volume.shape[0] - 1, n + 2)[1:-1]}) or [0]


def count_phases(volume: Volume, n_slices: int = 8, smooth_px: float = 1.5,
                 prominence: float = 0.5, min_height: float = 0.02) -> dict:
    """Peaks and valleys of the grey levels in flat areas: {peaks, valleys}.

    A peak counts only if it rises above its surroundings by ``prominence`` of its own
    height (0.5: the gap beside it is at most half as high), so ripples are not phases.
    """
    from scipy.signal import find_peaks
    vals = []
    for z in _slices(volume, n_slices):
        a = volume.get_slice(0, z).astype(np.float32)
        slope = ndi.gaussian_gradient_magnitude(a, 1.5 * smooth_px)
        g = ndi.gaussian_filter(a, smooth_px)
        b = min(int(np.ceil(6 * smooth_px)), min(a.shape) // 4)   # filters mirror the image at
        inner = (slice(b, a.shape[0] - b), slice(b, a.shape[1] - b))  # its border: falsely flat
        a, slope, g = a[inner], slope[inner], g[inner]
        vals.append(g[(slope <= np.percentile(slope, 40)) & (a > 0)])
    x = np.concatenate(vals)
    if not len(x) or np.ptp(x) < 1e-6:
        raise ValueError("The volume has no grey-level contrast to segment.")
    lo, hi = np.percentile(x, [0.1, 99.9])
    h, e = np.histogram(x, 256, (lo, max(hi, lo + 1e-6)))
    c = (e[1:] + e[:-1]) / 2
    d = ndi.gaussian_filter1d(h.astype(float), 5)
    d /= d.max()
    pk, info = find_peaks(np.r_[0, d, 0], prominence=min_height)
    pk = [int(p) - 1 for p, r in zip(pk, info["prominences"]) if r >= prominence * d[p - 1]]
    valleys = [a + int(np.argmin(d[a:b])) for a, b in zip(pk[:-1], pk[1:])]
    return {"peaks": [float(c[p]) for p in pk], "valleys": [float(c[v]) for v in valleys]}


@op("segment.auto", inputs=("volume",))
def auto_segment(volume: Volume, phases: Optional[int] = None, fallback_phases: int = 3,
                 n_slices: int = 6, erode_px: int = 3, smooth: int = 3, n_estimators: int = 100,
                 class_names: Optional[dict] = None, model_path: Optional[str] = None) -> dict:
    """Segment phases with one click; counts the phases when the grey levels allow it."""
    from skimage.filters import threshold_multiotsu

    from .classifier import auto_annotations, random_forest
    from .objects import smooth_labels
    found = count_phases(volume)
    counted = len(found["peaks"])
    if phases is not None and phases < 2:
        raise ValueError("phases must be 2 or more")
    k = int(phases or (counted if counted >= 2 else fallback_phases))
    if k == counted:
        edges, how = found["valleys"], "gaps between grey-level peaks"
    else:
        s = np.concatenate([ndi.gaussian_filter(volume.get_slice(0, z).astype(np.float32), 1.5)
                            [::3, ::3].ravel() for z in _slices(volume, 8)])
        edges, how = [float(t) for t in threshold_multiotsu(s[s > 0], classes=k)], "multi-Otsu"
    lim = [-np.inf, *edges, np.inf]
    ann = auto_annotations(volume, classes=k, n_slices=n_slices, erode_px=erode_px,
                           bands=list(zip(lim[:-1], lim[1:])))
    missing = sorted(set(range(1, k + 1)) - set(np.unique(ann.numpy()).tolist()))
    if missing:
        raise ValueError(f"No clear examples of phase(s) {missing} on the example slices: "
                         "try fewer phases, a smaller erode_px or more n_slices.")
    names = dict(enumerate(NAMES.get(k, [f"phase {i}" for i in range(1, k + 1)]), 1))
    names.update({int(a): b for a, b in (class_names or {}).items()})
    r = random_forest(volume, ann, classes=k, class_names=names, n_estimators=n_estimators,
                      model_path=model_path)
    out = r["volume"]
    out = smooth_labels(out, smooth) if smooth and smooth > 1 else out.derive(out.numpy())
    lab = out.numpy()
    n = np.bincount(lab.ravel(), minlength=k + 1)[1:k + 1]
    confident = phases is not None or counted >= 2
    out.name = f"{volume.name}_auto"
    out.meta["segmenter"] = {"type": "auto", "phases": k, "phase_count_confident": confident,
                             "phases_given": phases is not None, "peaks": found["peaks"],
                             "thresholds": edges, "split_by": how}
    table = pd.DataFrame({
        "phase": range(1, k + 1), "name": [names[i] for i in range(1, k + 1)],
        "fraction": n / max(n.sum(), 1),
        "mean_intensity": ndi.mean(volume.numpy(), lab, index=np.arange(1, k + 1)),
        "phase_count_confident": confident})
    note = (f"{k} phases" + (" (as given)." if phases is not None else ", counted from clear gaps "
            "in the grey levels.") if confident else
            f"The grey levels show no clear gaps, so the {k} phases are a guess. Check the result, "
            "set the number of phases, or paint a few strokes.")
    out.meta["segmenter"]["note"] = note
    return {"volume": out, "phases": table, "model": r["model"], "note": note}


__all__ = ["auto_segment", "count_phases"]
