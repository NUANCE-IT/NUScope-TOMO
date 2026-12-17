"""Publication-quality 3D rendering and animation (GPU, off-screen).

Scenes are in physical units (µm). Typical figures:

* ``render_volume``   – direct volume rendering of grey values
* ``render_phases``   – smooth iso-surfaces of segmented classes over an
  orthoslice cut-away (the classic Avizo figure)
* ``render_objects``  – every separated object coloured by a measurement
* ``turntable``       – MP4/GIF orbit around any scene

Surface renders take ``lighting=``: ``"studio"`` (default, three soft lights),
``"flat"`` (one headlight, no modelling), ``"shadows"`` (key light with cast
shadows and ambient occlusion) or ``"dramatic"`` (low side light, deep
shadows). The same presets as the Studio 3D view; the key light is placed
relative to the camera.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pyvista as pv
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from ..core.volume import Volume

pv.OFF_SCREEN = True

# colour-blind-safe, high-contrast categorical palette (Okabe–Ito inspired)
from .palette import PALETTE  # noqa: E402,F401
BG_TOP, BG_BOTTOM = "#1b2232", "#05070c"

# key light (azimuth, elevation in radians from the view direction, intensity), fill, shadows+AO
LIGHTING = {
    "studio": None,                                   # pyvista's "three lights" kit
    "flat": {"key": None, "fill": 1.0, "shadows": False},
    "shadows": {"key": (0.45, 0.55, 1.0), "fill": 0.5, "shadows": True},
    "dramatic": {"key": (1.0, 0.45, 1.15), "fill": 0.28, "shadows": True},
}


def _light(p: pv.Plotter, bounds, lighting: str):
    if lighting not in LIGHTING:
        raise ValueError(f"lighting must be one of {', '.join(LIGHTING)}")
    cfg = LIGHTING[lighting]
    if cfg is None:
        return
    p.remove_all_lights()
    p.add_light(pv.Light(light_type="headlight", intensity=cfg["fill"]))
    if cfg["key"]:
        az, el, inten = cfg["key"]
        b = np.asarray(bounds, float).reshape(3, 2)
        c, diag = b.mean(1), np.linalg.norm(b[:, 1] - b[:, 0])
        cam = np.asarray(p.camera.position, float) - c
        view = cam / np.linalg.norm(cam)
        up = np.asarray(p.camera.up, float)
        right = np.cross(up, view)
        right /= np.linalg.norm(right) or 1
        up = np.cross(view, right)
        d = np.cos(el) * (np.cos(az) * view + np.sin(az) * right) + np.sin(el) * up
        p.add_light(pv.Light(position=tuple(c + 3 * diag * d), focal_point=tuple(c),
                             light_type="scene light", intensity=inten))
    if cfg["shadows"]:
        diag = np.linalg.norm(np.asarray(bounds, float).reshape(3, 2) @ [-1, 1])
        p.enable_shadows()
        p.enable_ssao(radius=0.02 * diag, bias=0.005 * diag, kernel_size=64)


def to_grid(vol: Volume, name: str = "values") -> pv.ImageData:
    """Volume → VTK image in µm (VTK x,y,z = data X, Y, Z)."""
    arr = vol.numpy()
    vz, vy, vx = (v / 1e3 for v in vol.voxel_size.as_tuple())
    g = pv.ImageData(dimensions=(arr.shape[2], arr.shape[1], arr.shape[0]),
                     spacing=(vx, vy, vz))
    g.point_data[name] = arr.ravel(order="C")
    return g


def mask_surface(mask: np.ndarray, spacing_nm, offset_vox=(0, 0, 0), smooth: float = 1.0,
                 decimate: float = 0.0) -> Optional[pv.PolyData]:
    """Smooth closed iso-surface of a binary mask, in µm."""
    if not mask.any():
        return None
    f = np.pad(mask.astype(np.float32), 2)
    if smooth:
        f = ndi.gaussian_filter(f, smooth)
    try:
        v, faces, normals, _ = marching_cubes(f, 0.5, spacing=tuple(spacing_nm))
    except (ValueError, RuntimeError):
        return None
    v = (v - 2 * np.asarray(spacing_nm) + np.asarray(offset_vox) * np.asarray(spacing_nm)) / 1e3
    v = v[:, ::-1]  # (z,y,x) → (x,y,z)
    poly = pv.PolyData(v, np.column_stack([np.full(len(faces), 3), faces]).ravel())
    if decimate:
        poly = poly.decimate(decimate)
    return poly


def _plotter(size=(1600, 1200)) -> pv.Plotter:
    p = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    p.set_background(BG_BOTTOM, top=BG_TOP)
    p.enable_anti_aliasing("ssaa")
    return p


def _finish(p: pv.Plotter, bounds, out: Optional[str], camera: Optional[dict],
            axes: bool = True, scale_bar: bool = True, lighting: str = "studio"):
    """Frame the scene. Camera dict: ``direction`` (from focal point towards
    the eye, data x/y/z), ``up`` and ``zoom``; or legacy azimuth/elevation.
    Default lays the long milling axis (Z) horizontally across the frame."""
    cam = {"direction": (0.9, 0.6, 0.35), "up": (0, 1, 0), "zoom": 1.35, **(camera or {})}
    if axes:
        box = pv.Box(bounds).outline()
        if (LIGHTING.get(lighting) or {}).get("shadows"):   # the shadow pass cannot draw lines
            box = box.tube(radius=0.0015 * np.linalg.norm(np.asarray(bounds, float).reshape(3, 2) @ [-1, 1]))
        p.add_mesh(box, color="#8a94a6", line_width=1.2)
    if scale_bar:
        _scale_bar(p, bounds)
    c = np.array([(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2,
                  (bounds[4] + bounds[5]) / 2])
    if "azimuth" in cam and "direction" not in (camera or {}):
        p.camera_position = "iso"
        p.camera.azimuth, p.camera.elevation = cam["azimuth"], cam.get("elevation", 20)
    else:
        d = np.asarray(cam["direction"], float)
        p.camera_position = [tuple(c + d / np.linalg.norm(d)), tuple(c), tuple(cam["up"])]
    p.reset_camera(bounds=bounds)
    p.camera.zoom(cam["zoom"])
    _light(p, bounds, lighting)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        p.screenshot(out)
    return p


def _scale_bar(p: pv.Plotter, bounds):
    """Bar along the Z (milling) edge of the box, label set clear of it."""
    x0, x1, y0, y1, z0, z1 = bounds
    span = z1 - z0
    nice = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    L = max([n for n in nice if n <= span * 0.3] or [span / 3])
    off = 0.06 * max(y1 - y0, x1 - x0)
    start = np.array([x1, y0 - off, z1 - L])
    p.add_mesh(pv.Tube(pointa=start, pointb=start + [0, 0, L], radius=span * 0.004),
               color="white")
    p.add_point_labels([start + [0, -1.6 * off, L / 2]], [f"{L:g} µm"], text_color="white",
                       font_size=22, shape=None, show_points=False, always_visible=True,
                       justification_horizontal="center")


def render_volume(vol: Volume, out: Optional[str] = None, cmap: str = "bone",
                  clim: Optional[Sequence[float]] = None,
                  opacity=(0.0, 0.0, 0.0, 0.02, 0.15, 0.5, 0.85),
                  size=(1600, 1200), camera: Optional[dict] = None, title: str = ""):
    g = to_grid(vol)
    arr = g.point_data["values"]
    clim = clim or np.percentile(arr[arr > 0] if (arr > 0).any() else arr, (30, 99.8))
    p = _plotter(size)
    p.add_volume(g, scalars="values", cmap=cmap, clim=clim, opacity=opacity,
                 show_scalar_bar=False, shade=False, blending="composite")
    if title:
        p.add_text(title, font_size=12, color="white", position="upper_left")
    return _finish(p, g.bounds, out, camera)


def phase_surfaces(labels: Volume, classes: Optional[Sequence[int]] = None,
                   smooth: float = 1.0, decimate: float = 0.5) -> dict[int, pv.PolyData]:
    lab = labels.numpy()
    classes = classes or [int(c) for c in np.unique(lab) if c != 0]
    out = {}
    for c in classes:
        s = mask_surface(lab == c, labels.voxel_size.as_tuple(), smooth=smooth, decimate=decimate)
        if s is not None:
            out[c] = s
    return out


def render_phases(labels: Volume, intensity: Optional[Volume] = None,
                  classes: Optional[Sequence[int]] = None, colors: Optional[dict] = None,
                  opacities: Optional[dict] = None, cutaway: bool = True,
                  out: Optional[str] = None, size=(1600, 1200), camera: Optional[dict] = None,
                  title: str = "", legend: bool = True, lighting: str = "studio"):
    """Iso-surfaces of classes; optional grey orthoslices of ``intensity``.

    With ``cutaway`` the front octant is removed so the interior and the
    raw data on the cut faces are visible.
    """
    lab = labels.numpy()
    names = labels.meta.get("classes", {})
    classes = classes or [int(c) for c in np.unique(lab) if c != 0]
    vs = labels.voxel_size.as_tuple()
    if cutaway:
        cz, cy, cx = (s // 2 for s in lab.shape)
        lab = lab.copy()
        lab[cz:, cy:, cx:] = 0
    p = _plotter(size)
    for i, c in enumerate(classes):
        s = mask_surface(lab == c, vs, decimate=0.4)
        if s is None:
            continue
        col = (colors or {}).get(c, PALETTE[i % len(PALETTE)])
        p.add_mesh(s, color=col, smooth_shading=True, specular=0.4, specular_power=20,
                   opacity=(opacities or {}).get(c, 1.0),
                   label=names.get(str(c), f"class {c}"))
    g = to_grid(labels)
    if intensity is not None:
        gi = to_grid(intensity)
        clim = np.percentile(gi.point_data["values"], (1, 99.5))
        if cutaway:
            nz, ny, nx = intensity.shape
            iv = intensity.numpy()
            vz, vy, vx = (v / 1e3 for v in intensity.voxel_size.as_tuple())
            # three cut faces of the removed octant
            for plane in _cut_faces(iv, (nz // 2, ny // 2, nx // 2), (vz, vy, vx)):
                p.add_mesh(plane, scalars="values", cmap="gray", clim=clim,
                           show_scalar_bar=False, lighting=False)
        else:
            p.add_mesh(gi.slice_orthogonal(), cmap="gray", clim=clim, show_scalar_bar=False,
                       lighting=False)
    if legend:
        W, H = size
        for k, c in enumerate(classes):
            col = (colors or {}).get(c, PALETTE[classes.index(c) % len(PALETTE)])
            p.add_text(f"■ {names.get(str(c), f'class {c}')}", position=(W - 260, H - 50 - 34 * k),
                       font_size=13, color=col)
    if title:
        p.add_text(title, font_size=12, color="white", position="upper_left")
    return _finish(p, g.bounds, out, camera, lighting=lighting)


def _cut_faces(iv, centre, spacing_um):
    """Planes showing data on the three faces exposed by the cut-away octant."""
    cz, cy, cx = centre
    vz, vy, vx = spacing_um
    nz, ny, nx = iv.shape
    planes = []
    o = (cx * vx, cy * vy, cz * vz)
    planes.append(_plane(iv[cz, cy:, cx:], o, du=(vx, 0, 0), dv=(0, vy, 0)))   # z = cz
    planes.append(_plane(iv[cz:, cy, cx:], o, du=(vx, 0, 0), dv=(0, 0, vz)))   # y = cy
    planes.append(_plane(iv[cz:, cy:, cx], o, du=(0, vy, 0), dv=(0, 0, vz)))   # x = cx
    return planes


def _plane(img2d, origin, du, dv):
    """2D array (rows = v, cols = u) as a textured structured grid."""
    nv, nu = img2d.shape
    u, v = np.meshgrid(np.arange(nu), np.arange(nv))
    pts = (np.asarray(origin)[None, None, :] + u[..., None] * np.asarray(du)
           + v[..., None] * np.asarray(dv))
    g = pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2])
    g.point_data["values"] = img2d.ravel(order="F")
    return g


def render_objects(objects: Volume, values: Optional[dict] = None, cmap: str = "viridis",
                   clim: Optional[Sequence[float]] = None, label: str = "",
                   max_objects: int = 3000, context: Optional[Volume] = None,
                   out: Optional[str] = None, size=(1600, 1200),
                   camera: Optional[dict] = None, title: str = "", lighting: str = "studio"):
    """Each object as its own surface, coloured by ``values[label_id]``."""
    lab = objects.numpy()
    vs = objects.voxel_size.as_tuple()
    sl = ndi.find_objects(lab)
    meshes = []
    for i, s in enumerate(sl[:max_objects], 1):
        if s is None:
            continue
        sub = lab[s] == i
        m = mask_surface(sub, vs, offset_vox=[q.start for q in s], smooth=0.8)
        if m is None or m.n_points == 0:
            continue
        m.point_data["value"] = np.full(m.n_points,
                                        (values or {}).get(i, i), np.float32)
        meshes.append(m)
    p = _plotter(size)
    if meshes:
        merged = pv.merge(meshes)
        vals = merged.point_data["value"]
        p.add_mesh(merged, scalars="value", cmap=cmap,
                   clim=clim or np.percentile(vals, (2, 98)), smooth_shading=True,
                   specular=0.3, scalar_bar_args={"title": label, "color": "white",
                                                  "vertical": True, "position_x": 0.88,
                                                  "position_y": 0.2, "height": 0.6,
                                                  "title_font_size": 22,
                                                  "label_font_size": 18, "fmt": "%.2f" if (clim and max(clim) <= 10) else "%.0f",
                                                  "n_labels": 5})
    g = to_grid(objects)
    if context is not None:
        s = mask_surface(context.numpy() > 0, context.voxel_size.as_tuple(), decimate=0.6)
        if s is not None:
            p.add_mesh(s, color="#c8d0dc", opacity=0.08)
    if title:
        p.add_text(title, font_size=12, color="white", position="upper_left")
    return _finish(p, g.bounds, out, camera, lighting=lighting)


def render_network(nodes, links, context: Optional[Volume] = None, color_by: str = "coordination",
                   cmap: str = "plasma", size_col: str = "eq_diameter_nm", size_scale: float = 0.45,
                   out: Optional[str] = None, size=(1600, 1200), camera: Optional[dict] = None,
                   title: str = "", label: str = "", lighting: str = "studio"):
    """Ball-and-stick network: spheres at region centroids (diameter ∝ ``size_col``),
    tubes for links, both coloured by a node property."""
    pts = nodes[["x_um", "y_um", "z_um"]].to_numpy()
    p = _plotter(size)
    cloud = pv.PolyData(pts)
    cloud.point_data["value"] = nodes[color_by].to_numpy().astype(np.float32)
    cloud.point_data["radius"] = (nodes[size_col].to_numpy() / 1e3 * size_scale).astype(np.float32)
    balls = cloud.glyph(scale="radius", orient=False, geom=pv.Sphere(radius=1.0, theta_resolution=16,
                                                                     phi_resolution=16))
    vals = cloud.point_data["value"]
    clim = (float(np.nanmin(vals)), float(np.nanpercentile(vals, 99)))
    if len(links):
        a = links["a"].to_numpy() - 1
        b = links["b"].to_numpy() - 1
        lines = np.column_stack([np.full(len(a), 2), a, b]).ravel()
        net = pv.PolyData(pts, lines=lines)
        net.point_data["value"] = vals
        p.add_mesh(net.tube(radius=0.018), scalars="value", cmap=cmap, clim=clim,
                   show_scalar_bar=False, smooth_shading=True, opacity=0.9)
    p.add_mesh(balls, scalars="value", cmap=cmap, clim=clim, smooth_shading=True, specular=0.4,
               scalar_bar_args={"title": label or color_by, "color": "white", "vertical": True,
                                "position_x": 0.88, "position_y": 0.2, "height": 0.6,
                                "title_font_size": 22, "label_font_size": 18, "fmt": "%.0f",
                                "n_labels": 5})
    if context is not None:
        g = to_grid(context)
        bounds = g.bounds
    else:
        lo, hi = pts.min(0), pts.max(0)
        bounds = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    if title:
        p.add_text(title, font_size=12, color="white", position="upper_left")
    return _finish(p, bounds, out, camera, lighting=lighting)


def render_field(field: Volume, mask: Volume, cmap: str = "coolwarm", label: str = "",
                 out: Optional[str] = None, size=(1600, 1200), camera: Optional[dict] = None,
                 title: str = "", context: Optional[Volume] = None, lighting: str = "studio"):
    """Phase surface coloured by a scalar field defined inside it (e.g. the
    steady-state concentration of a transport simulation)."""
    surf = mask_surface(mask.numpy() > 0, mask.voxel_size.as_tuple(), smooth=1.0, decimate=0.3)
    f = field.numpy()
    inside = np.isfinite(f)
    # extend values outward (nearest inside voxel) so surface samples never see the outside
    _, idx = ndi.distance_transform_edt(~inside, return_indices=True)
    f = f[tuple(idx)]
    g = to_grid(field.derive(f.astype(np.float32)), "field")
    probe = surf.copy()
    b = np.array(g.bounds).reshape(3, 2)
    probe.points = np.clip(probe.points, b[:, 0] + 1e-6, b[:, 1] - 1e-6)  # stay inside the grid
    surf.point_data["field"] = probe.sample(g).point_data["field"]
    sampled = surf
    p = _plotter(size)
    p.add_mesh(sampled, scalars="field", cmap=cmap, clim=(0, 1), smooth_shading=True,
               specular=0.3, scalar_bar_args={"title": label, "color": "white", "vertical": True,
                                              "position_x": 0.88, "position_y": 0.2,
                                              "height": 0.6, "title_font_size": 22,
                                              "label_font_size": 18, "fmt": "%.1f"})
    if title:
        p.add_text(title, font_size=12, color="white", position="upper_left")
    return _finish(p, g.bounds, out, camera, lighting=lighting)


def turntable(build: Callable[[], pv.Plotter], out: str, n_frames: int = 180,
              fps: int = 30, elevation_wobble: float = 8.0) -> str:
    """Orbit 360° around the scene produced by ``build()`` and write MP4/GIF."""
    import imageio.v2 as iio

    p = build()
    base_el = p.camera.elevation
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with iio.get_writer(out, fps=fps, quality=8, macro_block_size=8) as w:
        for k in range(n_frames):
            p.camera.azimuth = p.camera.azimuth + 360.0 / n_frames
            p.camera.elevation = base_el + elevation_wobble * np.sin(2 * np.pi * k / n_frames)
            p.render()
            w.append_data(p.screenshot(return_img=True))
    p.close()
    return out


__all__ = ["to_grid", "mask_surface", "render_volume", "phase_surfaces", "render_phases",
           "render_objects", "render_network", "render_field", "turntable", "PALETTE"]
