"""Model files: no pickle is opened, files stay inside the project, bad files are refused."""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
import pytest

from nuscope_tomo import Volume, VoxelSize
from nuscope_tomo.segment import PixelClassifier, random_forest
from nuscope_tomo.segment.modelfile import (ModelFileError, convert_pickle, forest_path,
                                            load_forest, read_header)


class Payload:
    """Unpickling this creates a file: the stand-in for an attacker's code."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _volume(seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((10, 64, 64), np.uint8)
    a[:, :32], a[:, 32:, :32], a[:, 32:, 32:] = 60, 130, 200
    return Volume((a + rng.normal(0, 10, a.shape)).clip(0, 255).astype(np.uint8),
                  VoxelSize(20, 5, 5), "img")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    v = _volume()
    path = tmp_path_factory.mktemp("model") / "rf.forest.npz"
    out = random_forest(v, classes=3, n_slices=3, sigmas=(1, 2), n_estimators=12,
                        class_names={1: "pore", 2: "grey", 3: "bright"}, model_path=str(path))
    return v, path, out


def _rewrite(src, dst, **change):
    """Copy a model file with some arrays replaced (or removed with None)."""
    with np.load(src, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    for k, val in change.items():
        if val is None:
            a.pop(k)
        else:
            a[k] = val(a[k]) if callable(val) else val
    with open(dst, "wb") as f:
        np.savez_compressed(f, **a)
    return dst


def test_forest_file_round_trip(trained, tmp_path):
    v, path, out = trained
    assert path.read_bytes()[:2] == b"PK"  # a zip of arrays, not a pickle
    clf = PixelClassifier.load(path)
    assert np.array_equal(clf.predict(v).numpy(), out["volume"].numpy())
    orig = out["model"]
    assert clf.class_names == {1: "pore", 2: "grey", 3: "bright"} and clf.sigmas == (1.0, 2.0)
    assert clf.n_train == orig.n_train and clf.train_slices == orig.train_slices
    assert [s["step"] for s in clf.lineage] == ["fit"]
    assert np.array_equal(clf.samples[0], orig.samples[0])
    assert np.array_equal(clf.samples[1], orig.samples[1])
    assert clf.rf.get_params() == orig.rf.get_params()
    X = np.random.default_rng(1).normal(0, 1, (500, clf.rf.n_features_in_)).astype(np.float32)
    assert np.allclose(clf.rf.predict_proba(X), orig.rf.predict_proba(X), rtol=0, atol=1e-12)
    assert np.allclose(clf.importances()["importance"], orig.importances()["importance"])
    assert read_header(path)["format"] == "nuscope-tomo-forest"
    # a loaded model can be re-trained and saved again
    ann = np.zeros(v.shape, np.uint8)
    ann[4, 2:10, 2:10], ann[4, 50:60, 50:60] = 1, 3
    clf.update(v, v.derive(ann, kind="labels"))
    again = PixelClassifier.load(clf.save(tmp_path / "rf2.forest.npz"))
    assert [s["step"] for s in again.lineage] == ["fit", "update"]
    assert np.array_equal(again.predict(v).numpy(), clf.predict(v).numpy())


def test_pickle_is_never_opened(trained, tmp_path):
    from nuscope_tomo.live import LiveSession
    from nuscope_tomo.segment import export_onnx
    marker = tmp_path / "ran"
    for name in ("evil.pkl", "evil.forest.npz"):
        bad = tmp_path / name
        bad.write_bytes(pickle.dumps(Payload(marker)))
        with pytest.raises(ModelFileError, match="pickle"):
            PixelClassifier.load(bad)
        with pytest.raises(ModelFileError, match="pickle"):
            LiveSession(tmp_path / "acq", tmp_path / "proj", VoxelSize(20, 5, 5), bad)
        with pytest.raises(ValueError, match="pickle"):
            random_forest(trained[0], init_model=str(bad))
        with pytest.raises(ValueError, match="pickle"):
            export_onnx(str(bad))
    # the converter opens pickles, but only the classes a forest is made of
    with pytest.raises(ModelFileError, match=r"refused \w+\.open"):
        convert_pickle(tmp_path / "evil.pkl")
    assert not marker.exists() and not (tmp_path / "evil.forest.npz.tmp").exists()


def test_models_are_not_saved_as_pickle(trained, tmp_path):
    v, path, out = trained
    with pytest.raises(ModelFileError, match="rf.forest.npz instead of rf.pkl"):
        out["model"].save(tmp_path / "rf.pkl")
    t = time.time()
    with pytest.raises(ModelFileError):  # refused before training, not after
        random_forest(v, classes=3, n_estimators=2000, model_path=str(tmp_path / "rf.pkl"))
    assert time.time() - t < 2 and not list(tmp_path.iterdir())
    assert forest_path("a/rf_335.pkl").name == "rf_335.forest.npz"
    assert forest_path("rf.forest.npz").name == "rf.forest.npz"


def test_convert_old_pickled_model(trained, tmp_path, capsys):
    from nuscope_tomo.cli import main
    v, path, out = trained
    old = out["model"]
    samples, lineage = old.samples, old.lineage
    try:  # a model as 0.3 pickled it: no stored samples, no lineage
        del old.samples, old.lineage
        (tmp_path / "old.pkl").write_bytes(pickle.dumps(old))
    finally:
        old.samples, old.lineage = samples, lineage
    (tmp_path / "v04.pkl").write_bytes(pickle.dumps(old))  # as 0.4.0 pickled it: with samples
    kept = PixelClassifier.load(convert_pickle(tmp_path / "v04.pkl"))
    assert np.array_equal(kept.samples[0], old.samples[0]) and kept.lineage == old.lineage
    assert main(["convert-model", str(tmp_path / "old.pkl")]) == 0
    assert "old.forest.npz" in capsys.readouterr().out
    clf = PixelClassifier.load(tmp_path / "old.forest.npz")
    assert np.array_equal(clf.predict(v).numpy(), out["volume"].numpy())
    assert clf.samples is None and clf.lineage == [] and clf.class_names[1] == "pore"
    with pytest.raises(ValueError, match="before NUScope-TOMO 0.4.0"):
        clf.update(v, v.derive(np.ones(v.shape, np.uint8), kind="labels"))
    (tmp_path / "evil.pkl").write_bytes(pickle.dumps(Payload(tmp_path / "ran")))
    assert main(["convert-model", str(tmp_path / "evil.pkl")]) == 1
    assert "Not converted" in capsys.readouterr().err and not (tmp_path / "ran").exists()
    (tmp_path / "text.pkl").write_text("not a model")
    with pytest.raises(ModelFileError, match="not a pickle"):
        convert_pickle(tmp_path / "text.pkl")


def _first_split(a_left):
    return int(np.flatnonzero(a_left != -1)[0])


@pytest.mark.parametrize("what, change", [
    ("child index", {"left_child": lambda a: np.where(np.arange(len(a)) == _first_split(a),
                                                       10**9, a)}),
    ("child index", {"right_child": lambda a: np.where(np.arange(len(a)) == _first_split(a),
                                                        0, a)}),          # a loop
    ("child index", {"left_child": lambda a: np.where(a > 0, -5, a)}),
    ("only one child", {"left_child": lambda a: np.full_like(a, -1)}),
    ("feature outside", {"feature": lambda a: np.where(a >= 0, 10**6, a)}),
    ("feature outside", {"feature": lambda a: np.where(a >= 0, -3, a)}),
    ("threshold", {"threshold": lambda a: np.full_like(a, np.nan)}),
    ("values", {"values": lambda a: a[:, :2]}),
    ("values", {"values": lambda a: np.full_like(a, np.inf)}),
    ("expected", {"tree_nodes": lambda a: a + 1}),
    ("tree_nodes", {"tree_nodes": lambda a: a.astype(float)}),
    ("must hold integers", {"feature": lambda a: a.astype(float)}),
    ("lacks left_child", {"left_child": None}),
    ("classes", {"classes": lambda a: a[::-1].copy()}),
    ("check predictions", {"values": lambda a: a[::-1].copy()}),          # a different forest
    ("check predictions", {"check_p": lambda a: a[:, ::-1].copy()}),
    ("check predictions", {"check_x": lambda a: a[:, :3]}),
    ("training samples", {"samples_y": lambda a: a[:-1]}),
    ("not a NUScope-TOMO model", {"meta": None}),
    ("not a NUScope-TOMO model", {"meta": lambda a: np.array('{"format": "other"}')}),
    ("model format 99", {"meta": lambda a: np.array(
        '{"format": "nuscope-tomo-forest", "format_version": 99}')}),
    ("unreadable header", {"meta": lambda a: np.array(
        '{"format": "nuscope-tomo-forest", "format_version": 1, "n_features": "many"}')}),
])
def test_damaged_model_files_are_refused(trained, tmp_path, what, change):
    bad = _rewrite(trained[1], tmp_path / "bad.forest.npz", **change)
    with pytest.raises(ModelFileError, match=what):
        load_forest(bad)


def test_other_files_are_refused(trained, tmp_path):
    marker = tmp_path / "ran"
    obj = tmp_path / "object.forest.npz"  # an npz that hides a pickle in an object array
    with open(obj, "wb") as f:
        np.savez(f, meta=np.array([Payload(marker)], dtype=object))
    for name, data in (("empty.forest.npz", b""), ("text.forest.npz", b"hello"),
                       ("cut.forest.npz", trained[1].read_bytes()[:2000])):
        (tmp_path / name).write_bytes(data)
    for name in ("object", "empty", "text", "cut"):
        with pytest.raises(ModelFileError, match="not a NUScope-TOMO model"):
            load_forest(tmp_path / f"{name}.forest.npz")
    assert not marker.exists()


def _wait(c, job):
    for _ in range(600):
        j = next(j for j in c.get("/api/jobs").json() if j["id"] == job)
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_studio_keeps_model_paths_inside_the_project(trained, tmp_path):
    from fastapi.testclient import TestClient
    from nuscope_tomo.studio.server import create_app
    v, good, out = trained
    proj, outside = tmp_path / "proj", tmp_path / "outside"
    (proj / "models").mkdir(parents=True)
    outside.mkdir()
    v.to_zarr(proj / "img.zarr")
    out["volume"].to_zarr(proj / "phases.zarr")
    (outside / "rf.forest.npz").write_bytes(good.read_bytes())       # a real model, wrong place
    (proj / "models" / "evil.pkl").write_bytes(pickle.dumps(Payload(tmp_path / "ran")))
    (proj / "models" / "evil.forest.npz").write_bytes(pickle.dumps(Payload(tmp_path / "ran")))
    links = hasattr(os, "symlink")
    if links:
        try:
            os.symlink(outside / "rf.forest.npz", proj / "models" / "link.forest.npz")
            os.symlink(outside, proj / "linked")
        except OSError:  # Windows without the privilege
            links = False
    c = TestClient(create_app(proj))
    listed = c.get("/api/project").json()
    assert listed["legacy_models"] == ["models/evil.pkl"]
    assert "models/evil.pkl" not in listed["models"]

    def agent(model):
        body = {"policy": "fixed", "clean": "img", "labels": "phases", "max_depth_um": 0.05}
        if model is not None:
            body["model"] = model
        return _wait(c, c.post("/api/agent/start", json=body).json()["job"])

    escapes = ["../outside/rf.forest.npz", str(outside / "rf.forest.npz"),
               "models/../../outside/rf.forest.npz"]
    if links:
        escapes += ["models/link.forest.npz", "linked/rf.forest.npz"]
    for model in escapes:
        j = agent(model)
        assert j["status"] == "error" and "outside the project" in j["error"], (model, j)
    for model in (None, "", 7):
        assert "inside the project" in agent(model)["error"]
    for model in ("models/evil.pkl", "models/evil.forest.npz"):
        j = agent(model)
        assert j["status"] == "error" and "pickle" in j["error"]

    def run(op, params, inputs=None):
        return _wait(c, c.post("/api/run", json={"op": op, "inputs": inputs or {},
                                                 "params": params}).json()["job"])

    for key, op in (("model_path", "segment.random_forest"), ("init_model", "segment.random_forest"),
                    ("scribbles", "segment.random_forest"), ("model_path", "segment.onnx"),
                    ("path", "io.save")):
        j = run(op, {key: "../outside/x.forest.npz", "n_estimators": 5}
                if op == "segment.random_forest" else {key: "../outside/x.forest.npz"},
                {"volume": "img"})
        assert j["status"] == "error" and "outside the project" in j["error"], (key, j)
    j = run("models.export_onnx", {"model_path": "models/evil.pkl", "out": "../outside/x.onnx"})
    assert j["status"] == "error" and "outside the project" in j["error"]
    j = run("segment.random_forest", {"init_model": "models/evil.pkl"}, {"volume": "img"})
    assert j["status"] == "error" and "pickle" in j["error"]
    # the wizard runs operations too, so the same rule holds there
    for op, params in (("segment.random_forest", {"init_model": "../outside/rf.forest.npz"}),
                       ("segment.auto", {"model_path": str(outside / "new.forest.npz")}),
                       ("io.save", {"path": "../outside/x.zarr"})):
        j = _wait(c, c.post("/api/wizard", json={
            "volume": "img", "steps": [{"op": op, "params": params}]}).json()["job"])
        assert j["status"] == "error" and "outside the project" in j["error"], (op, j)
    assert sorted(p.name for p in outside.iterdir()) == ["rf.forest.npz"]   # nothing written
    assert not (tmp_path / "ran").exists()
    # the same requests with files inside the project work
    (proj / "models" / "rf.forest.npz").write_bytes(good.read_bytes())
    j = run("segment.random_forest", {"init_model": "models/rf.forest.npz"}, {"volume": "img"})
    assert j["status"] == "done", j.get("error")
    j = agent("models/rf.forest.npz")
    assert j["status"] == "done", j.get("error")


def test_unet_checkpoint_cannot_run_code(tmp_path):
    torch = pytest.importorskip("torch")
    from nuscope_tomo.ai.segment import load_unet
    marker = tmp_path / "ran"
    torch.save({"state": {}, "info": {"steps": 1}, "classes": Payload(marker)}, tmp_path / "evil.pt")
    with pytest.raises(ValueError, match="opened safely"):
        load_unet(tmp_path / "evil.pt")
    torch.save(["not", "a", "checkpoint"], tmp_path / "list.pt")
    with pytest.raises(ValueError, match="not a NUScope-TOMO U-Net checkpoint"):
        load_unet(tmp_path / "list.pt")
    assert not marker.exists()
