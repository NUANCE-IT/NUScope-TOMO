"""Object classification: turn separated objects into classes you can count.

Takes the per-object table from ``analyze.objects`` (every object keeps its
label ID) and assigns each object a class, either

* **unsupervised** (``method="gmm"``): a Gaussian mixture on standardised
  shape, size, grey-value and EDS features. With ``n_classes=None`` the number
  of classes is chosen by BIC from 1 to ``max_classes``, so a single
  population is reported as one class rather than split for the sake of it; or
* **supervised** (``method="forest"``): a random forest trained on a few
  objects you tagged (``training={label_id: class_name}`` or a JSON file of the
  same mapping, e.g. written by Studio). Out-of-bag recall per class is reported.

Outputs
-------
objects : the input table plus ``class``, ``class_name`` and ``class_confidence``
          (the winning posterior probability). Class 0 = unassigned (missing
          features, or below ``min_confidence``).
classes : one row per class: count and number fraction (Wilson 95 % interval),
          share of the total object volume and the mean of each feature, both
          with bootstrap 95 % intervals. Border objects are left out of the
          statistics by default, as in ``summarize``.
fit     : how the model was chosen: BIC per number of classes (gmm) or
          training counts and out-of-bag recall (forest).
volume  : (when ``labels`` is given) a class map with the same geometry as the
          object labels; the object IDs themselves are unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..core.registry import op
from ..core.volume import Volume

DEFAULT_FEATURES = ("eq_diameter_nm", "sphericity", "solidity", "elongation", "flatness",
                    "mean_intensity")
_LOG = ("volume_um3", "surface_area_um2", "eq_diameter_nm", "feret_max_nm",
        "axis_major_nm", "axis_mid_nm", "axis_minor_nm", "voxels")
_NOT_FEATURES = {"label", "touches_border", "centroid_z_um", "centroid_y_um", "centroid_x_um",
                 "class", "class_name", "class_confidence", "trained"}


def _feature_columns(df: pd.DataFrame, features: Optional[Sequence[str]]) -> list[str]:
    if features:
        missing = [f for f in features if f not in df]
        if missing:
            raise KeyError(f"Feature(s) {missing} not in the object table; "
                           f"available: {sorted(c for c in df if c not in _NOT_FEATURES)}")
        return list(features)
    cols = [f for f in DEFAULT_FEATURES if f in df]
    cols += [c for c in df if c.endswith("_mean") and c not in cols]  # EDS element means
    if not cols:
        raise ValueError("No usable features in the object table; run analyze.objects first.")
    return cols


def _matrix(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = df[cols].to_numpy(np.float64, na_value=np.nan).copy()
    for j, c in enumerate(cols):
        if c in _LOG:
            X[:, j] = np.log10(np.clip(X[:, j], 1e-12, None))
    ok = np.isfinite(X).all(1)
    return X, ok


def _load_training(training) -> dict[int, str]:
    if training is None:
        raise ValueError("method='forest' needs training={object_label: class_name} "
                         "or the path of a JSON file with that mapping.")
    if isinstance(training, (str, Path)):
        training = json.loads(Path(training).read_text())
    return {int(k): str(v) for k, v in training.items()}


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _boot_mean(x: np.ndarray, rng, n_boot: int) -> tuple[float, float, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan, np.nan
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _class_table(df: pd.DataFrame, names: dict[int, str], cols: list[str],
                 exclude_border: bool, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = df[~df["touches_border"]] if exclude_border and "touches_border" in df else df
    vol = d["volume_um3"].to_numpy(float) if "volume_um3" in d else None
    total_n = len(d)
    rows = []
    for c in sorted(names):
        sel = (d["class"] == c).to_numpy()
        k = int(sel.sum())
        lo, hi = _wilson(k, total_n)
        row = {"class": c, "class_name": names[c], "n_objects": k,
               "number_fraction": k / total_n if total_n else np.nan,
               "number_fraction_ci_low": lo, "number_fraction_ci_high": hi}
        if vol is not None and total_n:
            row["volume_um3_total"] = float(vol[sel].sum())
            # share of object volume: resample objects (all classes together)
            idx = rng.integers(0, total_n, (n_boot, total_n))
            share = (vol[idx] * sel[idx]).sum(1) / np.maximum(vol[idx].sum(1), 1e-300)
            row["volume_share"] = float(vol[sel].sum() / vol.sum()) if vol.sum() else np.nan
            row["volume_share_ci_low"] = float(np.percentile(share, 2.5))
            row["volume_share_ci_high"] = float(np.percentile(share, 97.5))
        for col in dict.fromkeys(["eq_diameter_nm", *cols]):
            if col in d:
                m, l, h = _boot_mean(d[col].to_numpy(float)[sel], rng, n_boot)
                row[f"{col}_mean"], row[f"{col}_ci_low"], row[f"{col}_ci_high"] = m, l, h
        if "class_confidence" in d:
            row["mean_confidence"] = float(d["class_confidence"][sel].mean()) if k else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


@op("analyze.classify_objects", inputs=("objects", "labels"))
def classify_objects(objects: pd.DataFrame, labels: Optional[Volume] = None,
                     method: str = "gmm", features: Optional[Sequence[str]] = None,
                     n_classes: Optional[int] = None, max_classes: int = 6,
                     training=None, class_names: Optional[dict] = None,
                     min_confidence: float = 0.0, exclude_border: bool = True,
                     n_boot: int = 1000, seed: int = 0) -> dict:
    """Classify measured objects into populations, keeping every object ID."""
    if not isinstance(objects, pd.DataFrame):
        raise TypeError("analyze.classify_objects needs the object table from analyze.objects: "
                        "set inputs: {objects: <analyze.objects step id>, labels: <labels id>}")
    df = objects.copy()
    if df.empty:
        raise ValueError("The object table is empty.")
    cols = _feature_columns(df, features)
    X, ok = _matrix(df, cols)
    border = df["touches_border"].to_numpy(bool) if "touches_border" in df else np.zeros(len(df), bool)
    cls = np.zeros(len(df), np.int64)
    conf = np.full(len(df), np.nan)
    trained = np.zeros(len(df), bool)

    if method == "gmm":
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        fit_rows = ok & ~border if exclude_border and (ok & ~border).sum() >= 2 else ok
        if fit_rows.sum() < 2:
            raise ValueError("Fewer than two objects with complete features.")
        scaler = StandardScaler().fit(X[fit_rows])
        Z = scaler.transform(X[fit_rows])
        ks = [n_classes] if n_classes else list(range(1, max(1, min(max_classes, len(Z) // 5)) + 1))
        models, bic = {}, {}
        for k in ks:
            g = GaussianMixture(k, covariance_type="full", n_init=4, reg_covar=1e-3,
                                random_state=seed).fit(Z)
            models[k], bic[k] = g, g.bic(Z)
        best = n_classes or min(bic, key=bic.get)
        g = models[best]
        Zall = scaler.transform(X[ok])
        post = g.predict_proba(Zall)
        raw = post.argmax(1)
        # number classes by increasing size (first feature that is a size, else feature 0)
        size_j = next((j for j, c in enumerate(cols) if c in _LOG), 0)
        order = np.argsort(g.means_[:, size_j])
        rank = np.empty_like(order)
        rank[order] = np.arange(1, best + 1)
        cls[ok], conf[ok] = rank[raw], post.max(1)
        given = {int(k): str(v) for k, v in (class_names or {}).items()}
        names = {c: given.get(c, f"class_{c}") for c in range(1, best + 1)}
        fit = pd.DataFrame({"n_classes": list(bic), "bic": list(bic.values()),
                            "selected": [k == best for k in bic]})
    elif method == "forest":
        from sklearn.ensemble import RandomForestClassifier

        train = _load_training(training)
        ids = df["label"].to_numpy()
        tags = np.array([train.get(int(i), "") for i in ids], dtype=object)
        unknown = set(train) - set(int(i) for i in ids)
        if unknown:
            raise KeyError(f"Training object label(s) not in the table: {sorted(unknown)[:10]}")
        tagged = (tags != "") & ok
        uniq = sorted(set(train.values()))  # stable class numbers: alphabetical names
        if len(uniq) < 2:
            raise ValueError("Tag objects of at least two classes.")
        if np.isnan(X[tagged]).any() or tagged.sum() < len(uniq):
            raise ValueError("Every class needs at least one tagged object with complete features.")
        code = {n: i + 1 for i, n in enumerate(uniq)}
        y = np.array([code[t] for t in tags[tagged]])
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", oob_score=True,
                                    min_samples_leaf=1, random_state=seed).fit(X[tagged], y)
        post = rf.predict_proba(X[ok])
        cls[ok], conf[ok] = rf.classes_[post.argmax(1)], post.max(1)
        cls[tagged], conf[tagged], trained[tagged] = y, 1.0, True
        names = {i: n for n, i in code.items()}
        oob = rf.oob_decision_function_
        oob_pred = rf.classes_[np.nan_to_num(oob, nan=0).argmax(1)]
        fit = pd.DataFrame([{"class": i, "class_name": n, "n_training": int((y == i).sum()),
                             "oob_recall": float((oob_pred[y == i] == i).mean())}
                            for n, i in code.items()])
    else:
        raise ValueError(f"method must be 'gmm' or 'forest', not {method!r}")

    low = (conf < min_confidence) & ~trained
    cls[low] = 0
    df["class"] = cls
    df["class_name"] = [names.get(int(c), "unassigned") for c in cls]
    df["class_confidence"] = conf
    if method == "forest":
        df["trained"] = trained
    out = {"objects": df,
           "classes": _class_table(df, names, cols, exclude_border, n_boot, seed),
           "fit": fit}
    if labels is not None:
        lab_max = int(df["label"].max())
        lut = np.zeros(lab_max + 1, np.uint8)
        lut[df["label"].to_numpy()] = cls
        data = labels.data.map_blocks(lambda b: lut[np.clip(b, 0, lab_max)] * (b <= lab_max),
                                      dtype=np.uint8)
        out["volume"] = labels.derive(data, name="object_classes", kind="labels",
                                      classes={str(c): n for c, n in names.items()},
                                      class_features=cols, class_method=method)
    return out


__all__ = ["classify_objects", "DEFAULT_FEATURES"]
