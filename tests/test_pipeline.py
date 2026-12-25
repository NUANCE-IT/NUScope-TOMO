"""Ground-truth tests on synthetic phantoms (no real data needed)."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage as ndi

from nuscope_tomo import Volume, VoxelSize
from nuscope_tomo.analyze import measure_objects, phase_metrics
from nuscope_tomo.chem import chemical_phases, composition, denoise_counts, register_to_se, \
    simulate_eds
from nuscope_tomo.core.recipe import run_recipe
from nuscope_tomo.preprocess import align, destripe_slice, detect_sample_roi, estimate_drift
from nuscope_tomo.segment import PixelClassifier, auto_annotations, separate


def phantom(shape=(40, 192, 192), seed=0, corr=(2, 8, 8), fractions=(40, 75)):
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.random(shape), corr)
    t = np.percentile(f, fractions)
    return (np.digitize(f, t) + 1).astype(np.uint8)


def test_volume_zarr_roundtrip(tmp_path):
    a = (np.random.default_rng(0).random((10, 32, 48)) * 255).astype(np.uint8)
    v = Volume(a, VoxelSize(20, 4, 4), "t", meta={"note": 1})
    w = v.to_zarr(tmp_path / "t.zarr")
    assert w.shape == a.shape and np.array_equal(w.numpy(), a)
    assert w.voxel_size.as_tuple() == (20, 4, 4) and w.meta["note"] == 1
    p = w.preview(max_voxels=10 * 16 * 24)
    assert p.shape == (5, 16, 24) and p.voxel_size.z == 40


def test_detect_roi_excludes_cap_and_walls():
    z, h, w = 20, 300, 400
    rng = np.random.default_rng(1)
    img = np.zeros((z, h, w), np.float32)
    img[:, 60:280, 80:330] = 100 + rng.normal(0, 8, (z, 220, 250))   # sample
    img[:, 20:60, 80:330] = 230                                       # Pt cap
    roi = detect_sample_roi(Volume(img.clip(0, 255).astype(np.uint8)), margin=0)
    assert 58 <= roi["y"][0] <= 70 and abs(roi["x"][0] - 80) <= 4 and abs(roi["x"][1] - 330) <= 4


def test_multibaseline_alignment_beats_pairwise():
    rng = np.random.default_rng(0)
    base = ndi.gaussian_filter(rng.random((30, 256, 256)), (3, 4, 4)).astype(np.float32)
    n = 120
    true = np.cumsum(rng.normal(0, 0.8, (n, 2)), 0)
    true -= true[0]
    st = np.stack([ndi.shift(base[int(i * 0.2)], true[i], order=1) + rng.normal(0, .01, (256, 256))
                   for i in range(n)]).astype(np.float32)
    v = Volume(st)
    errs = {}
    for off in [(1,), (1, 2, 4, 8)]:
        d = estimate_drift(v, patch=200, offsets=off)
        e = -d[["dy", "dx"]].to_numpy() - true
        errs[off] = np.sqrt(((e - e.mean(0)) ** 2).mean())
    assert errs[(1, 2, 4, 8)] < 1.0
    assert errs[(1, 2, 4, 8)] < 0.5 * errs[(1,)]


def test_align_skips_registered_stack():
    st = np.repeat(phantom((1, 128, 128))[0:1] * 60, 20, 0).astype(np.uint8)
    out = align(Volume(st), patch=128)
    assert out["volume"].meta["aligned"] == "already registered"


def test_destripe_removes_vertical_stripes():
    rng = np.random.default_rng(0)
    clean = ndi.gaussian_filter(rng.random((256, 256)), 6) * 255
    stripes = np.tile(rng.normal(0, 12, 256), (256, 1))
    out = destripe_slice((clean + stripes).astype(np.float32), level=4, sigma=2)
    col_err = lambda a: np.std((a - clean).mean(0))  # noqa: E731
    assert col_err(out) < 0.3 * col_err(clean + stripes)


def test_object_measurements_on_spheres():
    vs = VoxelSize(10, 5, 5)
    z, y, x = np.ogrid[:60, :200, :200]
    m = np.zeros((60, 200, 200), np.uint32)
    for i, (r, c) in enumerate([(200, (300, 250, 250)), (120, (250, 750, 300))], 1):
        m[((z * 10 - c[0]) ** 2 + (y * 5 - c[1]) ** 2 + (x * 5 - c[2]) ** 2) <= r * r] = i
    df = measure_objects(Volume(m, vs, kind="labels")).set_index("label")
    for i, r in [(1, 200), (2, 120)]:
        assert df.loc[i, "eq_diameter_nm"] == pytest.approx(2 * r, rel=0.01)
        assert df.loc[i, "sphericity"] == pytest.approx(1.0, abs=0.03)
        assert df.loc[i, "surface_area_um2"] == pytest.approx(4 * np.pi * r * r / 1e6, rel=0.02)


def test_phase_metrics_percolation_and_fraction():
    lab = np.ones((20, 40, 40), np.uint8)
    lab[:, 18:22, 18:22] = 2  # a straight channel along z
    out = phase_metrics(Volume(lab, VoxelSize(10, 10, 10), kind="labels"))["phases"]
    ch = out.set_index("class").loc[2]
    assert ch["volume_fraction"] == pytest.approx(16 / 1600)
    assert ch["percolates_z"] and not ch["percolates_x"]
    assert ch["tortuosity_z"] == pytest.approx(1.0, abs=0.02)


def test_random_forest_segments_noisy_phantom():
    ph = phantom()
    rng = np.random.default_rng(2)
    img = Volume((ph * 50 + rng.normal(0, 22, ph.shape)).clip(0, 255).astype(np.uint8))
    ann = auto_annotations(img, classes=3, n_slices=4, erode_px=3)
    clf = PixelClassifier(sigmas=(1, 2, 4), n_estimators=40).fit(img, ann)
    pred = clf.predict(img).numpy()
    assert (pred == ph).mean() > 0.9


def test_watershed_separates_touching_spheres():
    z, y, x = np.ogrid[:40, :80, :120]
    m = (((z - 20) ** 2 + (y - 40) ** 2 + (x - 40) ** 2) <= 15 ** 2) | \
        (((z - 20) ** 2 + (y - 40) ** 2 + (x - 66) ** 2) <= 15 ** 2)
    lab = separate(Volume(m.astype(np.uint8), VoxelSize(10, 10, 10)), min_distance_nm=150, h_nm=10)
    assert lab.meta["n_objects"] == 2


def test_eds_registration_and_phase_recovery():
    from sklearn.metrics import adjusted_rand_score
    ph = phantom((40, 384, 384), corr=(3, 24, 24))
    rng = np.random.default_rng(3)
    se = Volume((ph * 60 + rng.normal(0, 8, ph.shape)).clip(0, 255).astype(np.uint8),
                VoxelSize(20, 5, 5))
    comp = {1: {"Ni": .6, "Mn": .2, "O": .2}, 2: {"Ni": .1, "Mn": .1, "O": .8},
            3: {"Ni": .05, "Mn": .75, "O": .2}}
    eds, truth = simulate_eds(ph, comp, se.voxel_size, bin_xy=8, every=2,
                              counts_per_pixel=80, shift_px=(1.2, -0.8))
    reg = register_to_se(eds, se)
    est = -np.median(reg.shifts_px, 0)
    assert np.allclose(est, truth["shift_px"], atol=0.3)
    lab, _ = chemical_phases(composition(denoise_counts(reg, 30)), 3)
    assert adjusted_rand_score(ph[reg.z_index].ravel(), lab.ravel()) > 0.6


def test_eds_tomography_op(tmp_path):
    ph = phantom((20, 192, 192), corr=(3, 24, 24))
    rng = np.random.default_rng(4)
    se = Volume((ph * 60 + rng.normal(0, 8, ph.shape)).clip(0, 255).astype(np.uint8),
                VoxelSize(20, 5, 5))
    labels = se.derive(ph.astype(np.uint8), kind="labels", classes={"1": "a", "2": "b", "3": "c"})
    comp = {1: {"Ni": .6, "Mn": .2, "O": .2}, 2: {"Ni": .1, "Mn": .1, "O": .8},
            3: {"Ni": .05, "Mn": .75, "O": .2}}
    eds, _ = simulate_eds(ph, comp, se.voxel_size, bin_xy=8, every=2, counts_per_pixel=80)
    for el, m in eds.maps.items():
        (tmp_path / el).mkdir()
        for k, img in enumerate(m):
            tifffile.imwrite(tmp_path / el / f"map_{k:03d}.tif", img.astype(np.float32))
    from nuscope_tomo.core.registry import get_op
    out = get_op("chem.eds_tomography").func(se, labels, eds_root=str(tmp_path),
                                             eds_voxel_nm=eds.voxel_size.as_tuple(), eds_every=2)
    assert len(out["registration"]) == eds.shape[0]
    assert out["chem_phases"].shape == (eds.shape[0], *se.shape[1:])
    assert set(out["composition_by_class"]["name"]) == {"a", "b", "c"}


def test_recipe_end_to_end(tmp_path):
    ph = phantom((12, 96, 128))
    folder = tmp_path / "slices"
    folder.mkdir()
    noisy = ph * 70.0 + np.random.default_rng(0).normal(0, 6, ph.shape)
    for i, s in enumerate(noisy):
        tifffile.imwrite(folder / f"img_{i + 1:03d}.tif", s.clip(0, 255).astype(np.uint8))
    recipe = tmp_path / "r.yaml"
    recipe.write_text(f"""
name: t
input: {{tiff_folder: {folder}, voxel_size_nm: [20, 5, 5]}}
steps:
  - op: preprocess.median
  - op: segment.multi_otsu
    id: seg
    params: {{classes: 3}}
    save: true
  - op: analyze.phases
    inputs: {{labels: seg}}
""")
    pipe = run_recipe(recipe, tmp_path / "proj", log=lambda *_: None)
    prov = json.loads((tmp_path / "proj" / "provenance.json").read_text())
    assert [s["op"] for s in prov["steps"]] == ["preprocess.median", "segment.multi_otsu",
                                               "analyze.phases"]
    assert (tmp_path / "proj" / "volumes" / "seg.zarr").exists()
    assert (pipe.results["seg"].numpy() == ph).mean() > 0.99


def test_studio_api(tmp_path):
    from fastapi.testclient import TestClient
    from nuscope_tomo.studio.server import create_app
    Volume(phantom((8, 64, 64)) * 60, VoxelSize(20, 5, 5), "img").to_zarr(tmp_path / "img.zarr")
    c = TestClient(create_app(tmp_path))
    p = c.get("/api/project").json()
    assert [v["id"] for v in p["volumes"]] == ["img"]
    assert c.get("/api/volume/img/info").json()["shape"] == [8, 64, 64]
    r = c.get("/api/volume/img/slice?axis=1&index=3")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    b = c.get("/api/volume/img/preview3d").content
    n = int.from_bytes(b[:4], "little")
    hdr = json.loads(b[4:4 + n])
    assert len(b) - 4 - n == int(np.prod(hdr["shape"]))
    assert any(o["name"] == "segment.random_forest" for o in c.get("/api/ops").json())


def test_triple_phase_boundary_straight_line():
    from nuscope_tomo.analyze import triple_phase_boundary
    lab = np.zeros((30, 40, 40), np.uint8)
    lab[:, :, :20], lab[:, :20, 20:], lab[:, 20:, 20:] = 1, 2, 3
    stats, _ = triple_phase_boundary(lab, (20, 10, 10), (1, 2, 3))
    assert stats["tpb_length_um"] == pytest.approx(0.6)
    assert stats["active_fraction"] == pytest.approx(1.0)
    lab[:, 30:35, 5:10] = 3  # an isolated inclusion of phase 3 inside phase 1 adds no TPB
    assert triple_phase_boundary(lab, (20, 10, 10), (1, 2, 3))[0]["tpb_length_um"] == \
        pytest.approx(0.6)


def test_transport_channel_and_block():
    from nuscope_tomo.analyze import effective_transport
    m = np.zeros((20, 30, 30), bool)
    m[:, 10:20, 10:20] = True
    r = effective_transport(m, (10, 10, 10), axis=0)
    assert r["D_eff_ratio"] == pytest.approx(r["porosity"], rel=1e-6)
    assert r["tortuosity_factor"] == pytest.approx(1.0, rel=1e-6)
    assert effective_transport(m, (10, 10, 10), axis=2)["D_eff_ratio"] == 0.0  # no path in x
    assert effective_transport(np.ones((12, 20, 20), bool), (20, 10, 10), 1)["D_eff_ratio"] == \
        pytest.approx(1.0)


def test_network_two_spheres_neck():
    from nuscope_tomo.analyze import extract_network
    z, y, x = np.ogrid[:40, :80, :120]
    m = (((z - 20) ** 2 + (y - 40) ** 2 + (x - 40) ** 2) <= 15 ** 2) | \
        (((z - 20) ** 2 + (y - 40) ** 2 + (x - 66) ** 2) <= 15 ** 2)
    lab = separate(Volume(m.astype(np.uint8), VoxelSize(10, 10, 10)), min_distance_nm=150,
                   h_nm=10).numpy()
    nodes, links = extract_network(lab, (10, 10, 10))
    assert list(nodes.coordination) == [1, 1] and len(links) == 1
    neck = 2 * np.sqrt(150 ** 2 - 130 ** 2)  # analytical neck diameter (nm)
    assert links.throat_diameter_nm[0] == pytest.approx(neck, abs=15)


def test_calibration_check_detects_wrong_slice_thickness():
    from nuscope_tomo.analyze import calibration_check
    rng = np.random.default_rng(0)
    iso = ndi.gaussian_filter(rng.random((120, 120, 120)), 6)[::2]  # true slices = 2 × pixel
    ok = calibration_check(Volume(iso, VoxelSize(20, 10, 10)))
    bad = calibration_check(Volume(iso, VoxelSize(50, 10, 10)))
    assert ok["warning"] == "" and abs(ok["z_over_xy"] - 1) < 0.15
    assert bad["warning"] and abs(bad["z_over_xy"] - 2.5) < 0.3


def test_integral_range_predicts_sampling_error():
    from nuscope_tomo.analyze import integral_range_cov
    fr, A, thr = [], [], None
    for seed in range(12):
        f = ndi.gaussian_filter(np.random.default_rng(seed).random((136,) * 3), 2,
                                mode="wrap")[20:-20, 20:-20, 20:-20]
        thr = np.percentile(f, 70) if thr is None else thr
        m = f > thr
        fr.append(m.mean())
        A.append(integral_range_cov(m, (10, 10, 10)))
    p, V = np.mean(fr), 96 ** 3 * 1e3 / 1e9
    predicted = np.sqrt(p * (1 - p) * np.median(A) / V)
    assert 0.6 < predicted / np.std(fr, ddof=1) < 1.6


def _noisy_phantom(noise, seed=0, shape=(12, 128, 128)):
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.random(shape), (2, 5, 5))
    ph = (np.digitize(f, np.percentile(f, [40, 75])) + 1).astype(np.uint8)
    clean = ph * 60.0 + 20
    return ph, clean, (clean + rng.normal(0, noise, ph.shape)).clip(0, 255).astype(np.uint8)


def test_noise2void_beats_input_noise():
    pytest.importorskip("torch")
    from nuscope_tomo.ai import denoise_n2v
    _, clean, noisy = _noisy_phantom(30)
    out = denoise_n2v(Volume(noisy), steps=300, batch=32).numpy().astype(float)
    psnr = lambda a: 10 * np.log10(255 ** 2 / np.mean((a - clean) ** 2))  # noqa: E731
    assert psnr(out) > psnr(noisy.astype(float)) + 6


def test_unet_from_scribbles_matches_forest():
    pytest.importorskip("torch")
    from nuscope_tomo.ai import unet_segment
    ph, _, noisy = _noisy_phantom(40)
    v = Volume(noisy)
    ann = auto_annotations(v, classes=3, n_slices=3, erode_px=3)
    rf = (PixelClassifier(n_estimators=40).fit(v, ann).predict(v).numpy() == ph).mean()
    un = (unet_segment(v, annotations=ann, classes=3, steps=300)["volume"].numpy() == ph).mean()
    assert un > rf - 0.03


def test_live_session_ingests_and_segments(tmp_path):
    from nuscope_tomo.live import LiveSession
    rng = np.random.default_rng(0)
    nz, h, w = 40, 200, 260
    f = ndi.gaussian_filter(rng.random((nz, 140, 200)), (2, 5, 5))
    ph = (np.digitize(f, np.percentile(f, [50])) + 1).astype(np.uint8)  # 2 phases
    frames = np.zeros((nz, h, w), np.uint8)
    frames[:, 40:180, 30:230] = (ph * 50 + 30 + rng.normal(0, 6, ph.shape)).clip(0, 255)
    frames[:, 15:40, 30:230] = 235  # Pt cap
    # model trained on processed-like data (same intensities, binned 2x)
    small = frames[:, 40:180, 30:230].reshape(nz, 70, 2, 100, 2).mean((2, 4)).astype(np.uint8)
    sv = Volume(small)
    clf = PixelClassifier(sigmas=(1, 2, 4), n_estimators=30,
                          class_names={1: "dark", 2: "bright"}).fit(
        sv, auto_annotations(sv, classes=2, n_slices=3, erode_px=2))
    clf.save(tmp_path / "m.forest.npz")
    acq = tmp_path / "acq"
    acq.mkdir()
    sess = LiveSession(acq, tmp_path / "proj", VoxelSize(20, 5, 5), tmp_path / "m.forest.npz",
                       stats_every=10, log=lambda *_: None)
    for i, fr in enumerate(frames):
        tifffile.imwrite(acq / f"slice_{i:03d}.tif", fr)
        sess.step()  # first poll sees the file, second confirms its size is stable
        sess.step()
    assert sess.stores["raw"].shape[0] == nz
    assert sess.stores["labels"].shape[0] == nz
    doc = json.loads((tmp_path / "proj" / "live" / "live.json").read_text())
    fr = {p["name"]: p["fraction"] for p in doc["phases"]}
    assert abs(fr["dark"] - 0.5) < 0.12 and doc["slices"] == 40


def test_advisor_finds_oversampling():
    from nuscope_tomo.advisor import advise, chord_lengths
    m = np.zeros((5, 50, 60), bool)
    m[:, :, 20:30] = True
    assert set(chord_lengths(m, 2, 10.0)) == {100.0}
    f = ndi.gaussian_filter(np.random.default_rng(0).random((48, 160, 160)), 8)
    lab = (f > np.median(f)).astype(np.uint8) + 1  # features ~100 nm, sampled at 5 nm / 10 nm
    rec = advise(Volume(lab, VoxelSize(10, 5, 5), kind="labels"))["recommendation"].iloc[0]
    assert rec.recommended_pixel_nm >= 10 and rec.recommended_slice_nm >= 20
    assert rec.max_change_at_recommendation <= 0.05


def test_cohort_detects_large_difference_not_noise():
    from nuscope_tomo.cohort import compare, summarize

    def sample(seed, q):
        f = ndi.gaussian_filter(np.random.default_rng(seed).random((60, 120, 120)), 2)
        return Volume((f > np.quantile(f, q)).astype(np.uint8) + 1, VoxelSize(10, 10, 10),
                      kind="labels")

    res = compare({"a": summarize(sample(0, 0.6)), "b": summarize(sample(1, 0.6)),
                   "c": summarize(sample(2, 0.3))})["tests"]
    frac = res[(res.metric == "fraction") & (res.phase == "2")]
    ab = frac[(frac.a == "a") & (frac.b == "b")].iloc[0]
    ac = frac[(frac.a == "a") & (frac.b == "c")].iloc[0]
    assert not ab.significant and ac.significant
    assert ab.min_detectable_rel > abs(ab.rel_difference)


def test_sparse_dkl_beats_interpolation():
    pytest.importorskip("torch")
    from nuscope_tomo.sparse import active_sparse, reconstruct_interpolate
    rng = np.random.default_rng(0)
    B, ny, nx = 4, 40, 40
    f = ndi.gaussian_filter(rng.random((ny * B, nx * B)), 3)
    ph = (f > np.median(f)).astype(int)
    se = (ph * 80 + 60 + rng.normal(0, 6, ph.shape)).astype(np.float32)
    truth = ph.reshape(ny, B, nx, B).mean((1, 3))[..., None]  # composition follows the phase
    meas = (truth + rng.normal(0, 0.15, truth.shape)).reshape(-1, 1)
    r = active_sparse(se, (ny, nx), B, lambda i: meas[i], budget=0.08, init=0.03, rounds=2,
                      patch=12)
    itp = reconstruct_interpolate((ny, nx), r["measured_idx"], r["measured_values"])
    rmse = lambda a: np.sqrt(np.mean((a - truth) ** 2))  # noqa: E731
    assert rmse(r["mean"]) < 0.8 * rmse(itp)


def test_autoscript_dry_run_records_calls_and_guards():
    from nuscope_tomo.autonomy import AutoScriptFIBSEM, SafetyError, SafetyLimits
    fib = AutoScriptFIBSEM(dry_run=True, limits=SafetyLimits(max_slices=2, max_slice_nm=50))
    fib.mill(20)
    fib.image(10, 2.0)
    fib.autofocus()
    fib.beam_shift(5, -3)
    calls = [c["call"] for c in fib.calls.entries]
    assert calls == ["patterning.create_cleaning_cross_section+run", "imaging.grab_frame",
                     "auto_functions.run_auto_focus", "beams.electron_beam.beam_shift"]
    assert fib.calls.entries[0]["height_m"] == pytest.approx(20e-9)
    assert fib.calls.entries[1]["hfw_m"] == pytest.approx(10e-9 * 1536)
    with pytest.raises(SafetyError):
        fib.mill(80)  # thicker than allowed
    with pytest.raises(SafetyError):
        fib.arm("yes")  # the arming phrase must be exact
    fib.mill(20)
    with pytest.raises(SafetyError):
        fib.mill(20)  # slice limit


def test_agent_on_twin_corrects_drift_and_focus():
    from nuscope_tomo.autonomy import DigitalTwin, Policy, SliceAndViewAgent
    rng = np.random.default_rng(0)
    f = ndi.gaussian_filter(rng.random((80, 96, 96)), (2, 4, 4))
    ph = (np.digitize(f, np.percentile(f, [50])) + 1).astype(np.uint8)
    clean = Volume((ph * 70 + 40).astype(np.float32), VoxelSize(20, 10, 10))
    labels = Volume(ph, VoxelSize(20, 10, 10), kind="labels")
    noisy = Volume((ph * 70 + 40 + rng.normal(0, 8, ph.shape)).clip(0, 255).astype(np.uint8))
    clf = PixelClassifier(sigmas=(1, 2), n_estimators=20, class_names={1: "a", 2: "b"}).fit(
        noisy, auto_annotations(noisy, classes=2, n_slices=3, erode_px=2))
    twin = DigitalTwin(clean, labels, {1: {"X": 1.0}, 2: {"Y": 1.0}}, noise_at_1us=8,
                       drift_nm_per_slice=15, defocus_px_per_slice=0.08)
    pol = Policy(max_depth_nm=1000, eds_every=0, stop_on_precision=False, stats_every=0)
    res = SliceAndViewAgent(twin, clf, pol).run()
    acts = res["decisions"].action.value_counts()
    assert res["slices"] >= 20 and acts.get("beam_shift", 0) > 0 and acts.get("autofocus", 0) > 0
    assert np.hypot(*twin.drift) < 60  # drift kept in check (would random-walk otherwise)


def test_cnmf_pansharpening_beats_upsampling():
    from nuscope_tomo.sparse import cnmf_pansharpen, fusion_metrics
    rng = np.random.default_rng(0)
    H = W = 128
    B, E = 8, 12
    f = ndi.gaussian_filter(rng.random((H, W)), 4)
    lab = np.digitize(f, np.percentile(f, [33, 66]))
    spec = np.abs(rng.normal(0, 1, (3, E))) + 0.1
    truth = spec[lab]
    X = truth + rng.normal(0, 0.05, truth.shape)
    YH = X.reshape(H // B, B, W // B, B, E).mean((1, 3))  # coarse full-spectrum map
    sel = [0, 3, 7]                                        # three fixed-wavenumber maps
    R = np.zeros((3, E))
    R[range(3), sel] = 1
    out = cnmf_pansharpen(YH, X[..., sel], R, B, n_components=3)["cube"]
    up = np.repeat(np.repeat(YH, B, 0), B, 1)
    m, u = fusion_metrics(out, truth), fusion_metrics(up, truth)
    assert m["cc"] > u["cc"] + 0.1 and m["sam"] < 0.6 * u["sam"]


def _two_populations(seed=0):
    """Small bright spheres and large dark rods (axis along X), known per object."""
    rng = np.random.default_rng(seed)
    shape, vs = (48, 240, 240), VoxelSize(10, 10, 10)
    lab = np.zeros(shape, np.uint32)
    img = np.full(shape, 60.0, np.float32)
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    truth, k = {}, 0
    for gz in range(3):
        for gy in range(5):
            for gx in range(4):
                cz, cy, cx = 8 + gz * 16, 24 + gy * 48, 30 + gx * 60
                k += 1
                if (gy + gz + gx) % 2:
                    r = rng.uniform(4.0, 5.0)
                    m = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= r * r
                    truth[k], val = "sphere", 200
                else:
                    a, b = rng.uniform(20, 24), rng.uniform(5.5, 6.5)
                    m = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 + ((z - cz) / b) ** 2 <= 1
                    truth[k], val = "rod", 120
                lab[m], img[m] = k, val
    img += rng.normal(0, 4, shape)
    return Volume(lab, vs, kind="labels"), Volume(img, vs), truth


def test_classify_objects_unsupervised_finds_two_populations():
    from nuscope_tomo.analyze import classify_objects
    labels, img, truth = _two_populations()
    df = measure_objects(labels, img)
    out = classify_objects(df, labels, method="gmm", max_classes=4)
    fit = out["fit"]
    assert int(fit.loc[fit.selected, "n_classes"].iloc[0]) == 2
    o = out["objects"].set_index("label")
    # class 1 = smaller objects = spheres; IDs are unchanged
    assert all((o.loc[i, "class"] == 1) == (t == "sphere") for i, t in truth.items())
    cls = out["classes"].set_index("class")
    assert cls.loc[1, "n_objects"] == sum(t == "sphere" for t in truth.values())
    assert cls.loc[1, "number_fraction_ci_low"] < cls.loc[1, "number_fraction"] \
        < cls.loc[1, "number_fraction_ci_high"]
    assert cls.loc[2, "volume_share"] > 0.8
    cmap = out["volume"].numpy()
    lab = labels.numpy()
    assert cmap.dtype == np.uint8 and set(np.unique(cmap)) == {0, 1, 2}
    for i in (1, 2, 5):
        assert np.all(cmap[lab == i] == o.loc[i, "class"])


def test_classify_objects_single_population_stays_one_class():
    from nuscope_tomo.analyze import classify_objects
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"label": np.arange(1, 81), "touches_border": False,
                       "volume_um3": rng.lognormal(-3, 0.1, 80),
                       "eq_diameter_nm": rng.normal(400, 15, 80),
                       "sphericity": rng.normal(0.9, 0.02, 80)})
    out = classify_objects(df, method="gmm", features=["eq_diameter_nm", "sphericity"])
    assert out["fit"].set_index("n_classes").loc[1, "selected"]
    assert (out["objects"]["class"] == 1).all()


def test_classify_objects_from_tagged_examples(tmp_path):
    from nuscope_tomo.analyze import classify_objects
    labels, img, truth = _two_populations(seed=1)
    df = measure_objects(labels, img)
    tags = {i: t for i, t in list(truth.items())[:6]}
    path = tmp_path / "tags.json"
    path.write_text(json.dumps({str(k): v for k, v in tags.items()}))
    out = classify_objects(df, labels, method="forest", training=str(path),
                           features=["eq_diameter_nm", "elongation", "mean_intensity"])
    o = out["objects"].set_index("label")
    assert all(o.loc[i, "class_name"] == t for i, t in truth.items())
    assert o.loc[list(tags), "trained"].all()
    assert set(out["fit"]["class_name"]) == {"sphere", "rod"}
    assert out["volume"].meta["classes"] == {"1": truth[1], "2": "rod" if truth[1] == "sphere"
                                             else "sphere"}


def test_classify_objects_in_recipe(tmp_path):
    from nuscope_tomo.core.recipe import Pipeline, Step
    labels, img, truth = _two_populations()
    pipe = Pipeline(tmp_path, log=lambda s: None)
    pipe.results.update(labels=labels, image=img)
    pipe.run_step(Step("analyze.objects", id="measured", inputs={"labels": "labels",
                                                                  "intensity": "image"}))
    pipe.run_step(Step("analyze.classify_objects", id="cls", save=True,
                       inputs={"objects": "measured", "labels": "labels"},
                       params={"class_names": {1: "small", 2: "large"}}))
    t = pd.read_csv(tmp_path / "tables" / "cls.classes.csv")
    assert list(t["class_name"]) == ["small", "large"]
    assert (tmp_path / "tables" / "cls.objects.csv").exists()
    v = Volume.from_zarr(tmp_path / "volumes" / "cls.zarr")
    assert v.kind == "labels" and v.meta["classes"]["2"] == "large"
    with pytest.raises(TypeError, match="object table"):
        pipe.run_step(Step("analyze.classify_objects", inputs={"labels": "labels"}))


def test_studio_classifies_from_tags(tmp_path):
    import time as _t
    from fastapi.testclient import TestClient
    from nuscope_tomo.studio.server import create_app
    labels, img, truth = _two_populations(seed=2)
    labels.to_zarr(tmp_path / "particles.zarr")
    (tmp_path / "tables").mkdir()
    measure_objects(labels, img).to_csv(tmp_path / "tables" / "particles_measured.csv", index=False)
    c = TestClient(create_app(tmp_path))
    assert c.get("/api/object-tags").json() == {}
    tags = {str(i): t for i, t in list(truth.items())[:6]}
    assert c.post("/api/object-tags", json=tags).json()["n"] == 6
    c.get("/api/project")
    job = c.post("/api/run", json={"op": "analyze.classify_objects", "params": {"method": "forest",
              "training": "@tags", "features": ["eq_diameter_nm", "elongation", "mean_intensity"]},
              "inputs": {"objects": "tables/particles_measured.csv", "labels": "particles"}}).json()["job"]
    for _ in range(200):
        j = next(j for j in c.get("/api/jobs").json() if j["id"] == job)
        if j["status"] != "running":
            break
        _t.sleep(0.1)
    assert j["status"] == "done", j.get("error")
    assert any(o.endswith("_classes.csv") for o in j["outputs"])
    assert any(not o.endswith(".csv") for o in j["outputs"])  # the class map volume


def _dataset_with_new_phase(seed=2):
    """A: three phases. B: the same kind of sample plus a bright fourth phase
    (inclusions), and sparse strokes on that new phase only."""
    rng = np.random.default_rng(seed)
    phA = phantom(seed=0)
    A = Volume((phA * 50 + rng.normal(0, 22, phA.shape)).clip(0, 255).astype(np.uint8), name="A")
    phB = phantom(seed=5)
    z, y, x = np.ogrid[:40, :192, :192]
    for cz, cy, cx in rng.uniform([5, 20, 20], [35, 172, 172], (25, 3)):
        phB[((z - cz) * 2) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 49] = 4
    B = Volume((np.array([0, 50, 100, 150, 235])[phB] + rng.normal(0, 22, phB.shape))
               .clip(0, 255).astype(np.uint8), name="B")
    sc = np.zeros(phB.shape, np.uint8)
    for zz in range(0, 40, 3):
        core = ndi.binary_erosion(phB[zz] == 4, iterations=2)
        sc[zz][core & (rng.random(core.shape) < 0.3)] = 4
    return A, phA, B, phB, B.derive(sc, kind="labels")


def test_random_forest_retrains_with_old_and_new_annotations(tmp_path):
    from nuscope_tomo.segment import random_forest
    A, phA, B, phB, annB = _dataset_with_new_phase()
    path = tmp_path / "models" / "rf.forest.npz"
    first = random_forest(A, classes=3, n_slices=4, sigmas=(1, 2, 4), n_estimators=40,
                          model_path=str(path))
    acc_A = (first["volume"].numpy() == phA).mean()
    # only the new phase is annotated on B: the stored samples supply the other three
    out = random_forest(B, annotations=annB, init_model=str(path),
                        class_names={4: "inclusion"}, model_path=str(tmp_path / "rf2.forest.npz"))
    pred = out["volume"].numpy()
    assert (pred[phB == 4] == 4).mean() > 0.7
    assert (pred == phB).mean() > 0.93
    clf = PixelClassifier.load(tmp_path / "rf2.forest.npz")
    assert (clf.predict(A).numpy() == phA).mean() > acc_A - 0.01  # nothing forgotten
    assert [s["step"] for s in clf.lineage] == ["fit", "update"]
    assert clf.lineage[1]["parent"]["sha256"] == out["volume"].meta["classifier"]["parent_model"]["sha256"]
    assert clf.class_names[4] == "inclusion"
    # applying a saved model without new annotations does not re-train it
    again = random_forest(A, init_model=str(path))["volume"].numpy()
    assert np.array_equal(again, first["volume"].numpy())
    # models saved before 0.4.0 carry no training samples
    clf.samples = None
    with pytest.raises(ValueError, match="before NUScope-TOMO 0.4.0"):
        clf.update(B, annB)


def test_unet_fine_tunes_and_applies_saved_model(tmp_path):
    torch = pytest.importorskip("torch")
    from nuscope_tomo.ai import unet_segment
    from nuscope_tomo.ai.segment import load_unet
    A, phA, B, phB, _ = _dataset_with_new_phase()
    path = tmp_path / "unet.pt"
    first = unet_segment(A, classes=3, n_slices=4, steps=150, model_path=str(path))
    pa = first["volume"].numpy()
    # apply only: same predictions, no training table
    applied = unet_segment(A, init_model=str(path))
    assert "training" not in applied and np.array_equal(applied["volume"].numpy(), pa)
    # fine-tune on B with sparse strokes of all four phases: the output layer grows to 4
    rng = np.random.default_rng(0)
    sc = np.zeros(phB.shape, np.uint8)
    for z in (6, 18, 30):
        for c in (1, 2, 3, 4):
            core = ndi.binary_erosion(phB[z] == c, iterations=2)
            sc[z][core & (rng.random(core.shape) < (0.3 if c == 4 else 0.03))] = c
    enc0 = {k: v.clone() for k, v in load_unet(path)[0].down.state_dict().items()}
    tuned = unet_segment(B, annotations=B.derive(sc, kind="labels"), init_model=str(path),
                         steps=150, freeze_encoder=True, model_path=str(tmp_path / "unet2.pt"))
    assert len(tuned["training"]) == 150
    meta = tuned["volume"].meta["classifier"]
    assert meta["fine_tuned"] and meta["frozen_encoder"] and meta["lr"] == pytest.approx(3e-4)
    model, info, _ = load_unet(tmp_path / "unet2.pt")
    assert model.head.out_channels == 4 and info["parent_model"]["path"] == str(path)
    assert all(torch.equal(enc0[k], v.cpu()) for k, v in model.down.state_dict().items())
    assert (tuned["volume"].numpy()[phB == 4] == 4).mean() > 0.5


def test_studio_saves_and_retrains_models(tmp_path):
    import time as _t
    from fastapi.testclient import TestClient
    from nuscope_tomo.studio.server import create_app
    rng = np.random.default_rng(0)
    ph = phantom((12, 96, 96))
    Volume((ph * 50 + rng.normal(0, 15, ph.shape)).clip(0, 255).astype(np.uint8),
           VoxelSize(20, 5, 5), "img").to_zarr(tmp_path / "img.zarr")
    strokes = [{"class": c, "z": 5, "radius": 2, "points": [[int(y), int(x)]]}
               for c in (1, 2, 3) for y, x in np.argwhere(ph[5] == c)[::400]]
    c = TestClient(create_app(tmp_path))
    c.post("/api/annotations/img", json=strokes)

    def run(params):
        job = c.post("/api/run", json={"op": "segment.random_forest", "inputs": {"volume": "img"},
                                       "params": params}).json()["job"]
        for _ in range(300):
            j = next(j for j in c.get("/api/jobs").json() if j["id"] == job)
            if j["status"] != "running":
                return j
            _t.sleep(0.1)

    j = run({"scribbles": "@annotations", "classes": 3, "n_estimators": 20,
             "model_path": "models/rf_a.forest.npz"})
    assert j["status"] == "done", j.get("error")
    assert "models/rf_a.forest.npz" in c.get("/api/project").json()["models"]
    j = run({"scribbles": "@annotations", "init_model": "models/rf_a.forest.npz",
             "model_path": "models/rf_b.forest.npz"})
    assert j["status"] == "done", j.get("error")
    assert [s["step"] for s in PixelClassifier.load(tmp_path / "models/rf_b.forest.npz").lineage] == \
        ["fit", "update"]
    if importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("skl2onnx"):
        job = c.post("/api/run", json={"op": "models.export_onnx", "inputs": {},
                                       "params": {"model_path": "models/rf_b.forest.npz"}}).json()["job"]
        for _ in range(300):
            j = next(j for j in c.get("/api/jobs").json() if j["id"] == job)
            if j["status"] != "running":
                break
            _t.sleep(0.1)
        assert j["status"] == "done", j.get("error")
        assert "models/rf_b.onnx" in c.get("/api/project").json()["models"]
        j = run_op = c.post("/api/run", json={"op": "segment.onnx", "inputs": {"volume": "img"},
                                              "params": {"model_path": "models/rf_b.onnx"}}).json()
        for _ in range(300):
            j = next(j for j in c.get("/api/jobs").json() if j["id"] == run_op["job"])
            if j["status"] != "running":
                break
            _t.sleep(0.1)
        assert j["status"] == "done", j.get("error")


def test_onnx_export_matches_original_models(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    from nuscope_tomo.segment import export_onnx, onnx_segment, random_forest, read_meta
    rng = np.random.default_rng(2)
    ph = phantom()
    v = Volume((ph * 50 + rng.normal(0, 22, ph.shape)).clip(0, 255).astype(np.uint8))
    rf = random_forest(v, classes=3, n_slices=4, sigmas=(1, 2, 4), n_estimators=40,
                       class_names={1: "pore", 2: "matrix", 3: "particle"},
                       model_path=str(tmp_path / "rf.forest.npz"))
    rep = export_onnx(str(tmp_path / "rf.forest.npz"))
    assert rep["label_agreement"] == 1.0 and rep["max_prob_diff"] < 1e-5
    meta = read_meta(rep["onnx"])
    assert meta["type"] == "random_forest" and meta["sigmas"] == [1, 2, 4]
    assert meta["class_names"]["3"] == "particle" and len(meta["feature_names"]) == 25
    out = onnx_segment(v, rep["onnx"])
    assert np.array_equal(out.numpy(), rf["volume"].numpy())
    assert out.meta["classes"]["1"] == "pore"

    pytest.importorskip("torch")
    from nuscope_tomo.ai import unet_segment
    un = unet_segment(v, classes=3, n_slices=4, steps=100, model_path=str(tmp_path / "u.pt"))
    rep = export_onnx(str(tmp_path / "u.pt"), out=str(tmp_path / "exported" / "u.onnx"))
    assert rep["label_agreement"] == 1.0 and rep["max_logit_diff"] < 1e-3
    assert read_meta(rep["onnx"])["context_slices"] == 1
    agree = (onnx_segment(v, rep["onnx"]).numpy() == un["volume"].numpy()).mean()
    assert agree > 0.999


def test_onnx_runs_foreign_models(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from nuscope_tomo.segment import OnnxSegmenter, onnx_segment

    class Threshold(torch.nn.Module):  # a model "from elsewhere": no NUScope-TOMO metadata
        def __init__(self, cin, cout):
            super().__init__()
            self.conv = torch.nn.Conv2d(cin, cout, 1)
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.bias.zero_()
                mid = cin // 2
                if cout == 1:
                    self.conv.weight[0, mid] = 10.0
                    self.conv.bias[0] = -5.0          # > 0.5 after /255 → foreground
                else:
                    self.conv.weight[1, mid] = 10.0
                    self.conv.bias[1] = -5.0          # class 1 where bright, else 0

        def forward(self, x):
            return self.conv(x)

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (6, 150, 170)).astype(np.uint8)
    v = Volume(img)
    truth = (img / 255.0 > 0.5).astype(np.uint8)
    # fixed 64 x 64 input, one slice in, one channel out → tiled, thresholded mask
    p1 = tmp_path / "fixed.onnx"
    torch.onnx.export(Threshold(1, 1), (torch.zeros(1, 1, 64, 64),), str(p1),
                      input_names=["x"], dynamic_axes={"x": {0: "n"}}, dynamo=False)
    seg = OnnxSegmenter(p1, normalize="uint8")
    assert seg.kind == "foreign" and seg.tile == 64 and seg.channels == 1
    assert np.array_equal(seg.segment(v).numpy(), truth)
    # three slices in (context), two classes out, labels numbered from 0
    p2 = tmp_path / "ctx.onnx"
    torch.onnx.export(Threshold(3, 2), (torch.zeros(1, 3, 32, 32),), str(p2),
                      input_names=["x"], dynamic_axes={"x": {0: "n", 2: "h", 3: "w"}}, dynamo=False)
    out = onnx_segment(v, str(p2), normalize="uint8", first_label=0,
                       class_names={0: "dark", 1: "bright"})
    assert np.array_equal(out.numpy(), truth) and out.meta["classes"] == {"0": "dark", "1": "bright"}
    with pytest.raises(ValueError, match="normalize"):
        onnx_segment(v, str(p2), normalize="zscore")


def test_render_lighting_presets(tmp_path):
    import os
    import sys
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("VTK needs a display for off-screen GPU rendering (crashes on headless CI)")
    pytest.importorskip("pyvista")
    from PIL import Image
    from nuscope_tomo.viz import render_phases
    lab = Volume(phantom((24, 48, 48)).astype(np.uint8), VoxelSize(20, 10, 10), "ph", kind="labels")
    means = {}
    for L in ("flat", "studio", "shadows", "dramatic"):
        out = tmp_path / f"{L}.png"
        render_phases(lab, out=str(out), size=(320, 240), lighting=L)
        means[L] = np.asarray(Image.open(out).convert("L"), float).mean()
    assert len({round(v, 1) for v in means.values()}) == 4      # each preset looks different
    assert means["dramatic"] < means["shadows"]                 # deeper shadows, darker image
    with pytest.raises(ValueError, match="lighting"):
        render_phases(lab, lighting="neon")


def test_studio_lighting_controls():
    from pathlib import Path as _P
    static = _P(__file__).parents[1] / "nuscope_tomo" / "studio" / "static"
    html, js, gl = ((static / f).read_text() for f in ("index.html", "app.js", "gl.js"))
    for p in ("flat", "studio", "shadows", "dramatic"):
        assert f'data-p="{p}"' in html and f"{p}:" in js
    for u in ("lightDir", "shadows", "aoStrength", "shadowSoft"):
        assert f"uniform" in gl and u in gl.split("const FS")[1].split("`;")[0]


def _separate_spheres(shape=(32, 96, 96), n=4, seed=0):
    rng = np.random.default_rng(seed)
    z, y, x = np.indices(shape)
    lab = np.zeros(shape, np.uint16)
    k = 0
    for _ in range(500):
        r = rng.uniform(6, 9)
        c = rng.uniform([r, r, r], [s - r for s in shape])
        m = ((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) < r * r
        if (lab[ndi.binary_dilation(m, iterations=3)] > 0).any():
            continue
        k += 1
        lab[m] = k
        if k == n:
            break
    img = ndi.gaussian_filter((lab > 0).astype(np.float32), 1.0) * 150 + 50 + rng.normal(0, 10, shape)
    return Volume(img.clip(0, 255).astype(np.uint8), VoxelSize(10, 10, 10), "spheres"), lab


def test_sam_without_weights_says_how_to_get_them(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from nuscope_tomo.studio.server import create_app
    monkeypatch.setenv("NUSCOPE_SAM2_DIR", str(tmp_path / "none"))
    v, _ = _separate_spheres((16, 48, 48), n=1)
    v.to_zarr(tmp_path / "img.zarr")
    r = TestClient(create_app(tmp_path)).post(
        "/api/sam/slice", json={"volume": "img", "z": 1, "points": [[5, 5]]})
    assert r.status_code == 400                       # missing torch, sam2 or weights: a message
    if importlib.util.find_spec("torch") is None:
        from nuscope_tomo.cli import main
        assert "nuscope-tomo[sam]" in r.json()["detail"]
        assert main(["get-model", "sam2-tiny"]) == 1          # a message, not a traceback
        return
    from nuscope_tomo.ai import sam
    with pytest.raises(FileNotFoundError, match="get-model sam2-tiny"):
        sam.checkpoint("tiny")
    with pytest.raises(ValueError, match="one of"):
        sam.checkpoint("huge")
    if importlib.util.find_spec("sam2"):
        assert "get-model" in r.json()["detail"]


def test_sam_follows_clicked_objects_through_the_stack():
    pytest.importorskip("sam2")
    from nuscope_tomo.ai import sam
    try:
        sam.checkpoint("tiny")
    except FileNotFoundError:
        pytest.skip("SAM2 weights not downloaded (nuscope-tomo get-model sam2-tiny)")
    v, truth = _separate_spheres()
    z = int(np.argmax([len(np.unique(truth[k])) for k in range(truth.shape[0])]))
    ids = [int(i) for i in np.unique(truth[z]) if i][:2]
    prompts = [{"z": z, "object": i, "class": 1 + n,
                "points": [np.argwhere(truth[z] == i).mean(0).round().astype(int).tolist()]}
               for n, i in enumerate(ids)]
    mask, score = sam.sam_slice(v, z, prompts[0]["points"])
    t = truth[z] == ids[0]
    assert (mask & t).sum() / (mask | t).sum() > 0.7 and score > 0.5
    from concurrent.futures import ThreadPoolExecutor
    ask = [(z, prompts[0]["points"]), (z - 3, prompts[0]["points"]), (z, prompts[1]["points"])] * 2
    alone = [sam.sam_slice(v, *a)[0] for a in ask]
    with ThreadPoolExecutor(6) as ex:                           # quick clicks on several slices
        together = list(ex.map(lambda a: sam.sam_slice(v, *a)[0], ask))
    assert all(np.array_equal(a, b) for a, b in zip(alone, together))
    out = sam.sam_segment(v, prompts, class_names={1: "a", 2: "b"}).numpy()
    for n, i in enumerate(ids):
        o, t = out == 1 + n, truth == i
        assert (o & t).sum() / (o | t).sum() > 0.65            # ~1 px wider than the blur centre
        assert (o & (truth > 0) & ~t).sum() == 0                # never jumps to another sphere
    r = sam.sam_auto(v, z=z)
    assert len(r["objects"]) >= len(np.unique(truth[z])) - 1 - 1


def test_auto_segment_counts_phases_or_says_it_is_guessing(tmp_path):
    import time as _t
    from fastapi.testclient import TestClient
    from nuscope_tomo.segment import auto_segment, count_phases
    from nuscope_tomo.studio.server import create_app
    rng = np.random.default_rng(2)
    ph = phantom()
    v = Volume((ph * 50 + rng.normal(0, 25, ph.shape)).clip(0, 255).astype(np.uint8), name="img")
    r = auto_segment(v, n_estimators=30)
    assert len(r["phases"]) == 3 and r["phases"]["phase_count_confident"].all()
    assert (r["volume"].numpy() == ph).mean() > 0.9
    assert abs(r["phases"]["fraction"].sum() - 1) < 1e-6
    assert list(r["volume"].meta["classes"].values()) == ["dark phase", "grey phase", "bright phase"]
    # one material with a continuous spread of grey levels: no gaps, so it must not claim a count
    y = np.linspace(80, 160, 96)[None, :, None]
    ramp = Volume((y + rng.normal(0, 4, (12, 96, 96))).astype(np.uint8), name="ramp")
    assert len(count_phases(ramp)["peaks"]) < 2
    g = auto_segment(ramp, n_estimators=10)
    assert not g["phases"]["phase_count_confident"].any() and "guess" in g["note"]
    assert "as given" in auto_segment(ramp, phases=2, n_estimators=10)["note"]
    with pytest.raises(ValueError, match="contrast"):
        auto_segment(Volume(np.full((4, 32, 32), 7, np.uint8)))
    with pytest.raises(ValueError, match="2 or more"):
        auto_segment(v, phases=1)
    v.to_zarr(tmp_path / "img.zarr")
    c = TestClient(create_app(tmp_path))
    job = c.post("/api/run", json={"op": "segment.auto", "inputs": {"volume": "img"},
                                   "params": {"n_estimators": 10}}).json()["job"]
    for _ in range(600):
        j = next(j for j in c.get("/api/jobs").json() if j["id"] == job)
        if j["status"] != "running":
            break
        _t.sleep(0.1)
    assert j["status"] == "done", j.get("error")
    assert "3 phases" in j["note"] and any("phases.csv" in o for o in j["outputs"])
