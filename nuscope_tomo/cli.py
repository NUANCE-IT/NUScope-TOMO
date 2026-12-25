"""``nuscope`` command line.

    nuscope-tomo info   <volume.zarr | tiff folder>
    nuscope-tomo ops                       # list recipe operations and parameters
    nuscope-tomo run    recipe.yaml [-p project_dir]
    nuscope-tomo studio [project_dir] [--port 8765]
    nuscope-tomo app    [project_dir]          # the Studio in a desktop window
    nuscope-tomo watch  <acquisition folder> -p project --voxel 20 5 5 [--model rf.forest.npz]
    nuscope-tomo compare NAME=project_dir [NAME=project_dir ...] [--out dir]
    nuscope-tomo export-model models/rf.forest.npz [-o rf.onnx]   # random forest or U-Net → ONNX
    nuscope-tomo convert-model old_rf.pkl      # a pickled model (0.4.0 and earlier) → old_rf.forest.npz
    nuscope-tomo get-model sam2-tiny        # download SAM2.1 weights (tiny, small, base_plus, large)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nuscope-tomo", description="NUScope-TOMO — FIB-SEM tomography")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("info", help="describe a volume")
    a.add_argument("path")
    sub.add_parser("ops", help="list operations")
    r = sub.add_parser("run", help="run a YAML recipe")
    r.add_argument("recipe")
    r.add_argument("-p", "--project")
    s = sub.add_parser("studio", help="launch the browser UI")
    s.add_argument("project", nargs="?", default=".")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    d = sub.add_parser("app", help="open the Studio in a desktop window")
    d.add_argument("project", nargs="?")
    w = sub.add_parser("watch", help="live mode: analyse slices while the FIB mills")
    w.add_argument("folder")
    w.add_argument("-p", "--project", required=True)
    w.add_argument("--voxel", nargs=3, type=float, required=True, metavar=("Z", "Y", "X"),
                   help="voxel size in nm (slice thickness, pixel y, pixel x)")
    w.add_argument("--model", help="trained random forest (.forest.npz) for live segmentation")
    w.add_argument("--target", type=float, default=0.05, help="relative precision to reach")
    w.add_argument("--idle", type=float, default=60, help="stop after this many idle seconds")
    c = sub.add_parser("compare", help="compare samples with uncertainty-aware statistics")
    c.add_argument("samples", nargs="+", help="NAME=project_dir (a recipe output folder)")
    c.add_argument("--out", default="cohort")
    e = sub.add_parser("export-model", help="export a saved model (.forest.npz / .pt) to ONNX")
    e.add_argument("model")
    e.add_argument("-o", "--out", help="output .onnx (default: next to the model)")
    e.add_argument("--opset", type=int, default=17)
    g = sub.add_parser("get-model", help="download pretrained weights (SAM2.1)")
    g.add_argument("name", choices=["sam2-tiny", "sam2-small", "sam2-base_plus", "sam2-large"])
    k = sub.add_parser("convert-model", help="convert a random forest saved as .pkl by "
                                             "NUScope-TOMO 0.4.0 or earlier to a .forest.npz file")
    k.add_argument("model", help="a .pkl model you trained yourself")
    k.add_argument("-o", "--out", help="output .forest.npz (default: next to the model)")
    args = ap.parse_args(argv)

    if args.cmd == "info":
        from .core.volume import Volume
        from .io.stack import read_tiff_folder
        p = Path(args.path)
        v = Volume.from_zarr(p) if p.suffix == ".zarr" else read_tiff_folder(p)
        print(v)
        for k, val in v.meta.items():
            if not isinstance(val, list) or len(val) < 20:
                print(f"  {k}: {val}")
    elif args.cmd == "ops":
        from .core.registry import list_ops
        for name, spec in list_ops().items():
            print(f"{name:<34s} {spec.summary}")
            for k, d in spec.params().items():
                print(f"    {k} = {d!r}")
    elif args.cmd == "run":
        from .core.recipe import run_recipe
        pipe = run_recipe(args.recipe, args.project)
        print(f"done → {pipe.project}")
    elif args.cmd == "watch":
        from .core.volume import VoxelSize
        from .live import LiveSession
        LiveSession(args.folder, args.project, VoxelSize(*args.voxel), args.model,
                    target_rel_error=args.target).run(idle_timeout=args.idle)
    elif args.cmd == "compare":
        from .cohort import compare, load_project, plot
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        smp = {}
        for item in args.samples:
            name, _, path = item.partition("=")
            smp[name] = load_project(path)
        res = compare(smp)
        res["tests"].to_csv(out / "tests.csv", index=False)
        res["summary"].to_csv(out / "summary.csv", index=False)
        plot(res, str(out / "cohort.png"))
        print(res["tests"][["a", "b", "phase", "metric", "difference", "p_holm",
                            "significant"]].to_string())
    elif args.cmd == "export-model":
        from .segment.portable import export_onnx
        rep = export_onnx(args.model, args.out, args.opset)
        diff = rep.get("max_prob_diff", rep.get("max_logit_diff"))
        print(f"{rep['onnx']}  ({rep['bytes'] / 1e6:.1f} MB)  checked against the original: "
              f"labels agree {100 * rep['label_agreement']:.2f} %, max difference {diff:.2g}")
    elif args.cmd == "get-model":
        try:
            from .ai.sam import MODELS, download, model_dir
        except ImportError:
            print('SAM2 needs PyTorch and the sam2 package: pip install "nuscope-tomo[sam]"',
                  file=sys.stderr)
            return 1
        m = args.name.split("-", 1)[1]
        dst = model_dir() / MODELS[m][0]
        if dst.exists():
            print(f"already there: {dst}")
        else:
            print(f"downloading SAM2.1 {m} ({MODELS[m][2]}) from Meta → {dst}")
            download(m)
            print("done")
    elif args.cmd == "convert-model":
        from .segment.modelfile import ModelFileError, convert_pickle
        try:
            dst = convert_pickle(args.model, args.out)
        except (ModelFileError, OSError) as e:
            print(f"Not converted: {e}", file=sys.stderr)
            return 1
        print(f"{dst}  ({dst.stat().st_size / 1e6:.1f} MB). The .pkl is unchanged and no longer needed.")
    elif args.cmd == "app":
        from .app import main as app_main
        return app_main([args.project] if args.project else [])
    elif args.cmd == "studio":
        from .studio.server import serve
        serve(args.project, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
