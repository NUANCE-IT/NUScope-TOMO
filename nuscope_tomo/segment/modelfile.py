"""Random-forest model files (``.forest.npz``): plain arrays, no pickle.

A saved :class:`~nuscope_tomo.segment.classifier.PixelClassifier` is a NumPy
``.npz`` archive that holds only numeric arrays and one JSON text:

* ``meta``       JSON: format, versions, sigmas, class names, forest settings, lineage
* ``classes``    the class labels
* ``tree_nodes`` number of nodes of each tree; the node arrays below are the trees one after another
* ``left_child``, ``right_child``, ``feature``, ``threshold``, ``impurity``,
  ``n_node_samples``, ``weighted_n_node_samples``, ``missing_go_to_left``
* ``values``     class distribution of every node, (nodes, classes)
* ``check_x``, ``check_p``  a few feature vectors and the probabilities the model gave for them
* ``samples_x``, ``samples_y``  the stored training sample used for re-training (optional)

Reading it cannot run code (``allow_pickle=False``), unlike a pickle, which
runs whatever its author put in it. The trees are checked before they are
used (child and feature indices in range, no loops) and the forest must
reproduce ``check_p``, so a damaged file, or a scikit-learn version that reads
the trees differently, gives an error and not a wrong segmentation. The file
does not depend on scikit-learn's own pickle layout: models saved with scikit-learn 1.9
and 1.10 open in either, which their pickles do not.

Models saved as ``.pkl`` by NUScope-TOMO 0.4.0 and earlier are converted once with
``nuscope-tomo convert-model`` (:func:`convert_pickle`).
"""
from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

SUFFIX = ".forest.npz"
FORMAT = "nuscope-tomo-forest"
FORMAT_VERSION = 1
MAX_BYTES = 4 << 30          # refuse archives that unpack to more than this
MAX_NODES = 50_000_000
N_CHECK = 256

NODE_COLUMNS = ("left_child", "right_child", "feature", "threshold", "impurity",
                "n_node_samples", "weighted_n_node_samples", "missing_go_to_left")
_PARAMS = ("n_estimators", "criterion", "max_depth", "min_samples_split", "min_samples_leaf",
           "max_features", "bootstrap", "class_weight", "random_state", "n_jobs")
_ARRAYS = {"classes", "tree_nodes", "values", "check_x", "check_p", *NODE_COLUMNS}


class ModelFileError(ValueError):
    """The file is not a usable NUScope-TOMO model."""


def is_pickle(path: str | Path) -> bool:
    """True if the file starts like a pickle (and is not a zip/npz archive)."""
    with open(path, "rb") as f:
        head = f.read(2)
    return len(head) == 2 and head[0] == 0x80 and head[1] <= pickle.HIGHEST_PROTOCOL


def forest_path(path: str | Path) -> Path:
    """The ``.forest.npz`` name for a model path (``rf.pkl`` → ``rf.forest.npz``)."""
    p = Path(path)
    if p.name.endswith(SUFFIX):
        return p
    return p.with_name(p.name[: -len(p.suffix)] + SUFFIX if p.suffix else p.name + SUFFIX)


def check_save_path(path: str | Path) -> Path:
    """Random-forest models are only written as ``.forest.npz``."""
    p = Path(path)
    if not p.name.endswith(SUFFIX):
        raise ModelFileError(
            f"Random-forest models are saved as {SUFFIX} files (plain arrays, safe to open); "
            f"use {forest_path(p).name} instead of {p.name}.")
    return p


# ------------------------------------------------------------------ checking
def _check_trees(a: dict, n_features: int, n_classes: int) -> None:
    """Refuse node arrays that scikit-learn's tree code could not walk safely."""
    counts = np.asarray(a["tree_nodes"])
    if counts.ndim != 1 or counts.size == 0 or counts.dtype.kind not in "iu" or (counts < 1).any():
        raise ModelFileError("tree_nodes must list one positive node count per tree")
    total = int(counts.sum())
    if total > MAX_NODES:
        raise ModelFileError(f"{total} tree nodes is more than this version reads")
    for c in NODE_COLUMNS:
        if a[c].shape != (total,):
            raise ModelFileError(f"{c} has shape {a[c].shape}, expected ({total},)")
    for c in ("left_child", "right_child", "feature", "n_node_samples", "missing_go_to_left"):
        if a[c].dtype.kind not in "iu":
            raise ModelFileError(f"{c} must hold integers")
    for c in ("threshold", "impurity", "weighted_n_node_samples"):
        if a[c].dtype.kind != "f":
            raise ModelFileError(f"{c} must hold floating-point numbers")
    values = a["values"]
    if values.shape != (total, n_classes) or values.dtype.kind != "f":
        raise ModelFileError(f"values has shape {values.shape}, expected ({total}, {n_classes})")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ModelFileError("values must be finite and not negative")
    left, right = a["left_child"].astype(np.int64), a["right_child"].astype(np.int64)
    # node index inside its own tree, and the size of that tree, for every node
    start = np.repeat(np.cumsum(counts) - counts, counts)
    local = np.arange(total) - start
    size = np.repeat(counts, counts)
    leaf = left == -1
    if ((right == -1) != leaf).any():
        raise ModelFileError("a node has only one child")
    split = ~leaf
    # children come after their parent and stay inside the tree: no loops, no out-of-range reads
    for child in (left, right):
        if ((child[split] <= local[split]) | (child[split] >= size[split])).any():
            raise ModelFileError("a child index points outside its tree")
    feat = a["feature"].astype(np.int64)
    if ((feat[split] < 0) | (feat[split] >= n_features)).any():
        raise ModelFileError(f"a split uses a feature outside 0..{n_features - 1}")
    if not np.isfinite(a["threshold"][split]).all():
        raise ModelFileError("a split threshold is not a finite number")
    if not np.isin(a["missing_go_to_left"], (0, 1)).all():
        raise ModelFileError("missing_go_to_left must be 0 or 1")


def _depths(left: np.ndarray, right: np.ndarray) -> int:
    """Depth of one tree whose children always follow their parent."""
    depth = np.zeros(len(left), np.int64)
    for i in np.flatnonzero(left != -1):  # parents are visited before their children
        depth[left[i]] = depth[right[i]] = depth[i] + 1
    return int(depth.max())


# -------------------------------------------------------------------- saving
def _forest_arrays(rf) -> dict:
    states = [e.tree_.__getstate__() for e in rf.estimators_]
    out = {"tree_nodes": np.array([s["node_count"] for s in states], np.int64),
           "values": np.concatenate([np.asarray(s["values"])[:, 0, :] for s in states])
           .astype(np.float64)}
    for c in NODE_COLUMNS:
        if c in states[0]["nodes"].dtype.names:
            out[c] = np.concatenate([s["nodes"][c] for s in states])
        elif c == "missing_go_to_left":  # scikit-learn before 1.3
            out[c] = np.zeros(int(out["tree_nodes"].sum()), np.uint8)
        else:
            raise ModelFileError(f"this scikit-learn version stores no {c} for tree nodes")
    return out


def save_forest(clf, path: str | Path) -> Path:
    """Write a PixelClassifier to ``path`` (must end in ``.forest.npz``)."""
    import sklearn

    from .. import __version__
    path = check_save_path(path)
    rf = clf.rf
    if not hasattr(rf, "estimators_"):
        raise ModelFileError("the classifier has not been trained")
    if getattr(rf, "n_outputs_", 1) != 1:
        raise ModelFileError("only single-output forests can be saved")
    classes = np.asarray(rf.classes_)
    if classes.dtype.kind not in "iu":
        raise ModelFileError("class labels must be integers")
    n_features = int(rf.n_features_in_)
    a = _forest_arrays(rf)
    a["classes"] = classes.astype(np.int64)
    _check_trees(a, n_features, len(classes))  # before the forest is asked to predict anything
    samples = getattr(clf, "samples", None)
    rng = np.random.default_rng(0)
    if samples is not None and len(samples[1]):
        X = np.asarray(samples[0], np.float32)
        a["check_x"] = X[rng.choice(len(X), min(N_CHECK, len(X)), replace=False)]
        a["samples_x"], a["samples_y"] = X, np.asarray(samples[1]).astype(np.int64)
    else:
        a["check_x"] = rng.normal(0, 1, (N_CHECK, n_features)).astype(np.float32)
    a["check_p"] = rf.predict_proba(a["check_x"]).astype(np.float64)
    params = {k: v for k, v in rf.get_params().items() if k in _PARAMS}
    meta = {"format": FORMAT, "format_version": FORMAT_VERSION, "nuscope_tomo": __version__,
            "scikit_learn": sklearn.__version__, "n_features": n_features,
            "sigmas": [float(s) for s in clf.sigmas],
            "class_names": {str(int(k)): str(v) for k, v in clf.class_names.items()},
            "n_train": int(getattr(clf, "n_train", 0)),
            "train_slices": [int(z) for z in getattr(clf, "train_slices", [])],
            "lineage": getattr(clf, "lineage", []) or [], "params": params}
    try:
        text = json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ModelFileError(f"the model's settings cannot be written as JSON: {e}") from e
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:  # a name of our own: np.savez would append .npz to it
        np.savez_compressed(f, meta=np.array(text), **a)
    tmp.replace(path)
    return path


# ------------------------------------------------------------------- loading
def _read_arrays(path: Path) -> dict:
    if is_pickle(path):
        raise ModelFileError(
            f"{path.name} is a pickle file. Opening a pickle runs the code stored in it, so "
            f"NUScope-TOMO no longer loads models that way. If you made this model yourself "
            f"with NUScope-TOMO 0.4.0 or earlier, convert it once:\n"
            f"    nuscope-tomo convert-model \"{path}\"\n"
            f"and use the {SUFFIX} file it writes.")
    try:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
                raise ModelFileError(f"{path.name} unpacks to more than {MAX_BYTES >> 30} GB")
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except ModelFileError:
        raise
    except (zipfile.BadZipFile, ValueError, OSError, EOFError, KeyError) as e:
        raise ModelFileError(f"{path.name} is not a NUScope-TOMO model file ({e})") from e


def _meta(a: dict, path: Path) -> dict:
    try:
        raw = a["meta"]
        if raw.dtype.kind != "U" or raw.shape != ():
            raise ValueError("meta is not a text")
        meta = json.loads(str(raw))
        if meta.get("format") != FORMAT:
            raise ValueError("no NUScope-TOMO model header")
    except (KeyError, ValueError, AttributeError) as e:
        raise ModelFileError(f"{path.name} is not a NUScope-TOMO model file ({e})") from e
    if meta.get("format_version") != FORMAT_VERSION:
        raise ModelFileError(f"{path.name} has model format {meta.get('format_version')}; this "
                             f"version of NUScope-TOMO reads format {FORMAT_VERSION}")
    return meta


def _build_forest(a: dict, meta: dict):
    """A scikit-learn forest holding the stored trees.

    A small forest is trained on random numbers to get correctly initialised
    scikit-learn objects for the installed version; its trees are then replaced
    by the stored ones. Node fields this format does not store (they differ
    between scikit-learn versions) keep the value they have in that small
    forest for a leaf or for a split.
    """
    import copy

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    classes, n_features = a["classes"], int(meta["n_features"])
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (8 * len(classes), n_features)).astype(np.float32)
    rf = RandomForestClassifier(n_estimators=1, random_state=0, bootstrap=False,
                                n_jobs=1).fit(X, np.repeat(classes, 8))
    est0 = rf.estimators_[0]
    cls, args, state = est0.tree_.__reduce__()
    # a leaf and a split as this scikit-learn writes them
    ref = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
        np.array([[0.0], [1.0]], np.float32), [0, 1]).tree_.__getstate__()["nodes"]
    leaf_ref, split_ref = ref[ref["left_child"] == -1][0], ref[ref["left_child"] != -1][0]
    dtype = state["nodes"].dtype
    missing = [c for c in NODE_COLUMNS if c not in dtype.names and c != "missing_go_to_left"]
    if missing:
        raise ModelFileError(f"this scikit-learn version has no tree node field {missing}")
    trees, o = [], 0
    for n in a["tree_nodes"]:
        n = int(n)
        s = slice(o, o + n)
        o += n
        leaf = a["left_child"][s] == -1
        nodes = np.empty(n, dtype)
        nodes[leaf], nodes[~leaf] = leaf_ref, split_ref
        for c in NODE_COLUMNS:
            if c in dtype.names:
                nodes[c] = a[c][s]
        tree = cls(*args)
        tree.__setstate__({**state, "node_count": n, "nodes": nodes,
                           "max_depth": _depths(a["left_child"][s], a["right_child"][s]),
                           "values": np.ascontiguousarray(a["values"][s][:, None, :])})
        est = copy.copy(est0)
        est.tree_ = tree
        trees.append(est)
    rf.estimators_ = trees
    params = {k: v for k, v in (meta.get("params") or {}).items() if k in _PARAMS}
    rf.set_params(**{**params, "n_estimators": len(trees)})
    return rf


def load_forest(path: str | Path):
    """Read a ``.forest.npz`` model → PixelClassifier. Never unpickles."""
    import sklearn

    from .classifier import PixelClassifier
    path = Path(path)
    a = _read_arrays(path)
    meta = _meta(a, path)
    lost = sorted(_ARRAYS - set(a))
    if lost:
        raise ModelFileError(f"{path.name} lacks {', '.join(lost)}")
    try:
        n_features = int(meta["n_features"])
        sigmas = tuple(float(s) for s in meta["sigmas"])
        class_names = {int(k): str(v) for k, v in meta.get("class_names", {}).items()}
        lineage = list(meta.get("lineage") or [])
        train_slices = [int(z) for z in meta.get("train_slices", [])]
        n_train = int(meta.get("n_train", 0))
    except (KeyError, TypeError, ValueError) as e:
        raise ModelFileError(f"{path.name} has an unreadable header ({e})") from e
    classes = a["classes"]
    if classes.ndim != 1 or classes.dtype.kind not in "iu" or not 1 <= len(classes) <= 255 \
            or (np.diff(classes) <= 0).any():
        raise ModelFileError("classes must be 1 to 255 increasing integers")
    if not 1 <= n_features <= 100_000:
        raise ModelFileError(f"{n_features} features is not a usable model")
    _check_trees(a, n_features, len(classes))
    cx, cp = a["check_x"], a["check_p"]
    if cx.ndim != 2 or cx.shape[1] != n_features or cx.dtype.kind != "f" or not len(cx) \
            or cp.shape != (len(cx), len(classes)) or not np.isfinite(cx).all():
        raise ModelFileError("the stored check predictions do not fit the model")
    try:
        rf = _build_forest(a, meta)
        got = rf.predict_proba(cx.astype(np.float32))
    except ModelFileError:
        raise
    except Exception as e:  # scikit-learn refused the trees or the settings
        raise ModelFileError(
            f"{path.name} (saved with scikit-learn {meta.get('scikit_learn')}) cannot be "
            f"rebuilt with scikit-learn {sklearn.__version__}: {e}") from e
    if got.shape != cp.shape or not np.allclose(got, cp, rtol=0, atol=1e-9):
        raise ModelFileError(
            f"{path.name} does not reproduce its stored check predictions with scikit-learn "
            f"{sklearn.__version__} (saved with {meta.get('scikit_learn')}). The file is "
            f"damaged, or this scikit-learn version reads trees differently.")
    clf = PixelClassifier.__new__(PixelClassifier)
    clf.sigmas, clf.rf, clf.class_names = sigmas, rf, class_names
    clf.lineage, clf.n_train, clf.train_slices = lineage, n_train, train_slices
    clf.samples = None
    if "samples_x" in a or "samples_y" in a:
        sx, sy = a.get("samples_x"), a.get("samples_y")
        if sx is None or sy is None or sx.ndim != 2 or sx.shape[1] != n_features \
                or sx.dtype.kind != "f" or sy.shape != (len(sx),) or sy.dtype.kind not in "iu" \
                or not np.isfinite(sx).all():
            raise ModelFileError("the stored training samples do not fit the model")
        clf.samples = (sx.astype(np.float32), sy)
    return clf


def read_header(path: str | Path) -> dict:
    """The JSON header of a model file (no trees are built)."""
    path = Path(path)
    return _meta(_read_arrays(path), path)


# ------------------------------------------------------- old pickled models
# The only types a NUScope-TOMO (0.4.0 and earlier) random-forest pickle contains. Anything
# else in the file (os.system, builtins.eval, ...) stops the conversion.
_PICKLE_TYPES = {
    ("nuscope_tomo.segment.classifier", "PixelClassifier"),
    ("sklearn.ensemble._forest", "RandomForestClassifier"),
    ("sklearn.tree._classes", "DecisionTreeClassifier"),
    ("sklearn.tree._tree", "Tree"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
}


class _ForestUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _PICKLE_TYPES:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("refused a reference to data outside the file")


def pickled_sklearn_version(data: bytes) -> str | None:
    """The scikit-learn version a pickle was written with, read without running it."""
    import pickletools
    prev = None
    try:
        for _, arg, _ in pickletools.genops(data):
            if prev == "_sklearn_version" and isinstance(arg, str):
                return arg
            if isinstance(arg, str):
                prev = arg
    except Exception:
        pass
    return None


def convert_pickle(src: str | Path, out: str | Path | None = None) -> Path:
    """Convert a ``.pkl`` random forest from NUScope-TOMO 0.4.0 or earlier to ``.forest.npz``.

    The pickle is read with a loader that accepts only the classes such a model
    is made of and refuses everything else, and the trees are checked before
    use. Run it only on models you or a colleague trained: the conversion is a
    one-time step for your own files, not a way to open pickles from elsewhere.
    """
    import sklearn

    from .classifier import PixelClassifier
    src = Path(src)
    dst = check_save_path(out) if out else forest_path(src)
    data = src.read_bytes()
    if not is_pickle(src):
        raise ModelFileError(f"{src.name} is not a pickle file")
    saved = pickled_sklearn_version(data)
    import warnings
    try:
        with warnings.catch_warnings():  # the version difference is reported below, in our words
            warnings.simplefilter("ignore")
            clf = _ForestUnpickler(io.BytesIO(data)).load()
    except pickle.UnpicklingError as e:
        raise ModelFileError(
            f"{src.name} is not a NUScope-TOMO random-forest model and was not opened ({e}). "
            f"Do not load it with pickle unless you know where it came from.") from e
    except Exception as e:
        hint = (f" It was saved with scikit-learn {saved} and this is {sklearn.__version__}; "
                f"scikit-learn pickles do not carry over between versions. Run the conversion "
                f"once in an environment with scikit-learn=={saved}, for example\n"
                f"    uvx --with scikit-learn=={saved} nuscope-tomo convert-model \"{src}\"\n"
                f"The {SUFFIX} file it writes does not depend on the scikit-learn version." if saved and saved != sklearn.__version__
                else "")
        raise ModelFileError(f"{src.name} could not be read: {e}.{hint}") from e
    if not isinstance(clf, PixelClassifier) or not hasattr(getattr(clf, "rf", None),
                                                           "estimators_"):
        raise ModelFileError(f"{src.name} does not hold a trained NUScope-TOMO classifier")
    return save_forest(clf, dst)


__all__ = ["SUFFIX", "ModelFileError", "save_forest", "load_forest", "read_header",
           "convert_pickle", "forest_path", "check_save_path", "is_pickle"]
