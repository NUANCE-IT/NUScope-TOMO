"""Portable models: export trained segmenters to ONNX, and run ONNX models.

Export
------
``export_onnx("models/rf.forest.npz")`` or ``export_onnx("models/unet.pt")`` writes an
ONNX file next to the model (or to ``out``), checks it against the original
with ONNX Runtime and returns the largest difference. Everything needed to use
the file elsewhere is stored in its metadata (``nuscope_tomo.*`` keys):

* random forest: the ONNX graph classifies **feature vectors** (input
  ``features``, shape (N, F)); the 41 multi-scale features are computed by
  ``nuscope_tomo.segment.slice_features`` with the stored sigmas, after
  standardising each slice to mean 0, spread 1. Outputs: ``label`` and
  ``probabilities``.
* U-Net: input ``image`` (N, C, H, W) float32, the slice and its neighbours
  (C = 2 * context + 1), standardised with the volume's own mean and spread;
  H and W any multiple of ``pad_multiple``. Output ``logits`` (N, K, H, W);
  the class is argmax + 1.

Import
------
``segment.onnx`` runs an ONNX model on a volume, slice by slice. Models
exported by NUScope-TOMO are recognised from their metadata and need no
settings. Models from elsewhere (Amira/Avizo, ilastik, PyTorch, ...) are
treated as image-to-image networks: say how to normalise the input
(``normalize``), and the channels of the input are filled with neighbouring
slices. Fixed-size inputs are tiled with overlap. A one-channel output is
thresholded into a mask; several channels give argmax + ``first_label``.
Always check an imported model on a slice you know: preprocessing conventions
differ between programs and are not always stored in the file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .. import __version__
from ..core.registry import op
from ..core.volume import Volume

META_PREFIX = "nuscope_tomo."


def _ort():
    try:
        import onnxruntime as ort
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("ONNX support needs: pip install \"nuscope-tomo[onnx]\"") from e
    return ort


def _set_meta(model, meta: dict):
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = META_PREFIX + k, v if isinstance(v, str) else json.dumps(v)


def read_meta(path: str | Path) -> dict:
    """NUScope-TOMO metadata stored in an ONNX file ({} for foreign models)."""
    sess = _ort().InferenceSession(str(path), providers=["CPUExecutionProvider"])
    raw = sess.get_modelmeta().custom_metadata_map
    out = {}
    for k, v in raw.items():
        if k.startswith(META_PREFIX):
            try:
                out[k[len(META_PREFIX):]] = json.loads(v)
            except json.JSONDecodeError:
                out[k[len(META_PREFIX):]] = v
    return out


# --------------------------------------------------------------------- export
def _export_forest(src: Path, out: Path, opset: int) -> dict:
    from .classifier import PixelClassifier, feature_names, model_digest
    clf = PixelClassifier.load(src)  # first: a file that is not a model is refused as such
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    n_feat = clf.rf.n_features_in_
    onx = convert_sklearn(clf.rf, initial_types=[("features", FloatTensorType([None, n_feat]))],
                          options={id(clf.rf): {"zipmap": False}},
                          target_opset={"": opset, "ai.onnx.ml": 3})
    _set_meta(onx, {
        "version": __version__, "type": "random_forest",
        "features": "nuscope_tomo.segment.slice_features (per-slice standardised)",
        "sigmas": list(clf.sigmas), "feature_names": feature_names(clf.sigmas),
        "classes": [int(c) for c in clf.rf.classes_],
        "class_names": {str(k): v for k, v in clf.class_names.items()},
        "source_sha256": model_digest(src), "lineage": getattr(clf, "lineage", [])})
    out.write_bytes(onx.SerializeToString())
    # check: ONNX vs scikit-learn on real-looking feature vectors
    rng = np.random.default_rng(0)
    X = (clf.samples[0][rng.choice(len(clf.samples[0]), min(2000, len(clf.samples[0])),
                                   replace=False)]
         if getattr(clf, "samples", None) is not None
         else rng.normal(0, 1, (2000, n_feat)).astype(np.float32))
    sess = _ort().InferenceSession(str(out), providers=["CPUExecutionProvider"])
    lab, prob = sess.run(None, {"features": X.astype(np.float32)})
    ref = clf.rf.predict_proba(X)
    return {"max_prob_diff": float(np.abs(prob - ref).max()),
            "label_agreement": float((lab == clf.rf.predict(X)).mean())}


def _export_unet(src: Path, out: Path, opset: int) -> dict:
    import torch

    from ..ai.segment import load_unet
    from .classifier import model_digest
    model, info, names = load_unet(src)
    model.eval()
    cin = model.down[0][0].in_channels
    mult = 2 ** model.depth
    x = torch.randn(1, cin, 4 * mult, 4 * mult)
    torch.onnx.export(model, (x,), str(out), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "n", 2: "h", 3: "w"},
                                    "logits": {0: "n", 2: "h", 3: "w"}},
                      opset_version=opset, dynamo=False)
    import onnx
    onx = onnx.load(str(out))
    _set_meta(onx, {
        "version": __version__, "type": "unet", "context_slices": int(info.get("context_slices", 1)),
        "pad_multiple": mult, "normalize": "volume",
        "class_names": {str(k): v for k, v in (names or {}).items()},
        "classes": list(range(1, model.head.out_channels + 1)),
        "source_sha256": model_digest(src),
        "training": {k: info.get(k) for k in ("steps", "train_slices", "fine_tuned",
                                              "parent_model", "lineage") if k in info}})
    onnx.save(onx, str(out))
    sess = _ort().InferenceSession(str(out), providers=["CPUExecutionProvider"])
    xt = torch.randn(2, cin, 6 * mult, 5 * mult)
    with torch.no_grad():
        ref = model(xt).numpy()
    got = sess.run(None, {"image": xt.numpy()})[0]
    return {"max_logit_diff": float(np.abs(got - ref).max()),
            "label_agreement": float((got.argmax(1) == ref.argmax(1)).mean())}


@op("models.export_onnx", inputs=())
def export_onnx(model_path: str, out: Optional[str] = None, opset: int = 17) -> dict:
    """Export a saved random forest (.forest.npz) or U-Net (.pt) to ONNX, checked against the original."""
    from .modelfile import SUFFIX
    src = Path(model_path)
    forest = src.name.endswith(SUFFIX)
    stem = src.name[: -len(SUFFIX)] if forest else src.stem
    dst = Path(out) if out else src.with_name(stem + ".onnx")
    if forest:
        dst.parent.mkdir(parents=True, exist_ok=True)
        check = _export_forest(src, dst, opset)
    elif src.suffix == ".pt":
        dst.parent.mkdir(parents=True, exist_ok=True)
        check = _export_unet(src, dst, opset)
    elif src.suffix == ".pkl":
        raise ValueError(f"{src.name} is a pickled model, which NUScope-TOMO no longer opens. "
                         f"Convert it first: nuscope-tomo convert-model \"{src}\"")
    else:
        raise ValueError(f"Expected a {SUFFIX} (random forest) or .pt (U-Net) model, "
                         f"got {src.name}")
    return {"onnx": str(dst), "bytes": dst.stat().st_size, **check}


# --------------------------------------------------------------------- import
def _normalise(volume: Volume, how: str) -> tuple[float, float]:
    zs = np.linspace(0, volume.shape[0] - 1, min(12, volume.shape[0])).astype(int)
    pix = np.concatenate([volume.get_slice(0, int(z)).ravel()[::17] for z in zs]).astype(np.float32)
    if how == "volume":
        return float(pix.mean()), float(pix.std() + 1e-6)
    if how == "percentile":
        lo, hi = np.percentile(pix, [1, 99])
        return float(lo), float(max(hi - lo, 1e-6))
    if how == "minmax":
        return float(pix.min()), float(max(pix.max() - pix.min(), 1e-6))
    if how == "uint8":
        return 0.0, 255.0
    if how == "none":
        return 0.0, 1.0
    raise ValueError("normalize must be volume, percentile, minmax, uint8 or none")


def _tiles(n: int, size: int, overlap: int) -> list[int]:
    if n <= size:
        return [0]
    step = size - overlap
    starts = list(range(0, n - size, step)) + [n - size]
    return sorted(set(starts))


class OnnxSegmenter:
    """Runs an ONNX segmentation model slice by slice."""

    def __init__(self, path: str | Path, normalize: Optional[str] = None,
                 pad_multiple: Optional[int] = None, tile: Optional[int] = None,
                 overlap: int = 32, first_label: int = 1, threshold: float = 0.5,
                 providers: Optional[Sequence[str]] = None):
        ort = _ort()
        self.path = Path(path)
        self.meta = read_meta(path)
        self.sess = ort.InferenceSession(str(path), providers=list(providers or
                                                                   ["CPUExecutionProvider"]))
        inp = self.sess.get_inputs()[0]
        self.input_name, self.input_shape = inp.name, inp.shape
        self.kind = self.meta.get("type", "foreign")
        self.normalize = normalize or self.meta.get("normalize", "volume")
        self.pad = int(pad_multiple or self.meta.get("pad_multiple", 16))
        self.first_label, self.threshold = first_label, threshold
        self.overlap = overlap
        if self.kind != "random_forest":
            if len(self.input_shape) != 4:
                raise ValueError(f"Expected an image input (N, C, H, W); {self.path.name} has "
                                 f"input {inp.name} with shape {self.input_shape}")
            c = self.input_shape[1]
            self.channels = c if isinstance(c, int) else 1
            h, w = self.input_shape[2:]
            fixed = isinstance(h, int) and isinstance(w, int)
            self.tile = tile or (min(h, w) if fixed else None)

    @property
    def class_names(self) -> dict:
        return {int(k): v for k, v in self.meta.get("class_names", {}).items()}

    def _run_image(self, x: np.ndarray) -> np.ndarray:
        """x (N, C, H, W) float32 → logits/probabilities (N, K, H, W)."""
        n, c, h, w = x.shape
        if self.tile:
            t = self.tile
            out, wsum = None, np.zeros((h, w), np.float32)
            ph, pw = max(0, t - h), max(0, t - w)
            xp = np.pad(x, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")
            H, W = xp.shape[2:]
            for y0 in _tiles(H, t, self.overlap):
                for x0 in _tiles(W, t, self.overlap):
                    o = self.sess.run(None, {self.input_name: np.ascontiguousarray(
                        xp[:, :, y0:y0 + t, x0:x0 + t])})[0]
                    if out is None:
                        out = np.zeros((n, o.shape[1], H, W), np.float32)
                        wsum = np.zeros((H, W), np.float32)
                    # weight the tile centre more than its edges
                    wy = np.minimum(np.arange(t) + 1, t - np.arange(t)).astype(np.float32)
                    wt = np.minimum.outer(wy, wy)
                    out[:, :, y0:y0 + t, x0:x0 + t] += o * wt
                    wsum[y0:y0 + t, x0:x0 + t] += wt
            return (out / wsum)[:, :, :h, :w]
        ph, pw = (-h) % self.pad, (-w) % self.pad
        xp = np.pad(x, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")
        return self.sess.run(None, {self.input_name: xp})[0][:, :, :h, :w]

    def to_labels(self, out: np.ndarray) -> np.ndarray:
        if out.shape[1] == 1:  # binary mask
            p = out[:, 0]
            if p.min() < 0 or p.max() > 1:  # logits
                p = 1 / (1 + np.exp(-p))
            return (p >= self.threshold).astype(np.uint8)
        return (np.argmax(out, 1) + self.first_label).astype(np.uint8)

    def segment(self, volume: Volume, batch: int = 4) -> Volume:
        from .classifier import slice_features
        n = volume.shape[0]
        if self.kind == "random_forest":
            sig = self.meta["sigmas"]

            def block(b, block_info=None):
                z0, z1 = block_info[0]["array-location"][0]
                res = []
                for z in range(z0, z1):
                    F = slice_features(volume.get_slice(0, z), sig)
                    h, w, f = F.shape
                    lab = self.sess.run(None, {self.input_name: F.reshape(-1, f)})[0]
                    res.append(lab.reshape(h, w).astype(np.uint8))
                return np.stack(res)
        else:
            mu, sd = _normalise(volume, self.normalize)
            ctx = int(self.meta.get("context_slices", (self.channels - 1) // 2))
            if 2 * ctx + 1 != self.channels:
                raise ValueError(f"Input has {self.channels} channels; expected an odd number "
                                 f"(the slice and its neighbours)")

            def block(b, block_info=None):
                z0, z1 = block_info[0]["array-location"][0]
                res = []
                for s in range(z0, z1, batch):
                    zs = range(s, min(s + batch, z1))
                    x = np.stack([np.stack([volume.get_slice(0, int(np.clip(z + d, 0, n - 1)))
                                            for d in range(-ctx, ctx + 1)]) for z in zs])
                    x = ((x.astype(np.float32) - mu) / sd).astype(np.float32)
                    res.append(self.to_labels(self._run_image(x)))
                return np.concatenate(res)

        lab = volume.data.rechunk((16, -1, -1)).map_blocks(block, dtype=np.uint8)
        names = self.class_names
        return volume.derive(lab, name=f"{volume.name}_onnx", kind="labels",
                             classes={str(k): v for k, v in names.items()},
                             classifier={"type": f"onnx:{self.kind}", "model": str(self.path),
                                         "normalize": self.normalize,
                                         "nuscope_tomo_version": self.meta.get("version")})


@op("segment.onnx", inputs=("volume",))
def onnx_segment(volume: Volume, model_path: str = "", normalize: Optional[str] = None,
                 tile: Optional[int] = None, overlap: int = 32, first_label: int = 1,
                 threshold: float = 0.5, pad_multiple: Optional[int] = None,
                 class_names: Optional[dict] = None) -> Volume:
    """Segment with an ONNX model (exported by NUScope-TOMO or from another program)."""
    if not model_path:
        raise ValueError("Give model_path, the .onnx file to run.")
    seg = OnnxSegmenter(model_path, normalize=normalize, pad_multiple=pad_multiple, tile=tile,
                        overlap=overlap, first_label=first_label, threshold=threshold)
    out = seg.segment(volume)
    if class_names:
        out.meta["classes"] = {**out.meta.get("classes", {}),
                               **{str(k): v for k, v in class_names.items()}}
    return out


__all__ = ["export_onnx", "onnx_segment", "OnnxSegmenter", "read_meta"]
