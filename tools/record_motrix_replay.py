#!/usr/bin/env python3
"""Record a MotrixSim replay video (headless RenderApp capture) of tools/motrix_sim2sim.py.

Mirrors the MuJoCo recorder (tools/record_mujoco_replay.py) so both can be stitched side by side.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.motrix_sim2sim import PolicyBundle, load_motion, MotrixReplay  # noqa: E402

W, H = 960, 540


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion_name", "-n", default="hiphop_demo")
    ap.add_argument("--run", default=None)
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--motion", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--friction", nargs=3, type=float, default=(0.8, 0.01, 0.0001))
    ap.add_argument("--distance", type=float, default=1.05)
    ap.add_argument("--warmup", type=int, default=8)
    args = ap.parse_args()

    import motrixsim as mtx
    from motrixsim.render import RenderApp, RenderSettings

    if args.onnx:
        onnx_path = Path(args.onnx)
    else:
        runs = sorted((REPO_ROOT / "rl/runs" / args.motion_name).glob("20*"))
        rd = runs[-1] if not args.run else REPO_ROOT / "rl/runs" / args.motion_name / args.run
        onnx_path = rd / "policy.onnx"
    if args.motion:
        motion_npz = Path(args.motion)
    else:
        motion_npz = REPO_ROOT / "rl/tasks/supermimic/motion_reference" / args.motion_name / f"{args.motion_name}.npz"

    bundle = PolicyBundle(onnx_path)
    motion = load_motion(motion_npz, bundle)
    bam = json.loads((REPO_ROOT / "bam/hd1910M.json").read_text())
    rep = MotrixReplay(bundle, REPO_ROOT / "model/mjcf/scene_moziv1.1.xml", motion, bam,
                       friction=tuple(args.friction))
    model, data = rep.model, rep.data
    steps = args.steps if args.steps > 0 else rep.num_frames

    dr = mtx.SceneData(model, batch=[1])
    model.cameras.set_system_render_target("image", args.width, args.height)
    settings = RenderSettings.performance()
    settings.enable_shadow = True
    app = RenderApp(headless=True, fps=args.fps)
    app.launch(model, batch=1, render_offset=[[0, 0, 0]], render_settings=settings)
    app.system_camera.set_view([0.0, 0.0, 0.2], args.distance, -15.0, 135.0)
    app.system_camera.active = True

    def push_state() -> None:
        dr.reset(model, dof_pos=data.dof_pos[None, :].astype(np.float32),
                 dof_vel=data.dof_vel[None, :].astype(np.float32), forward_kinematic=True)
        p = data.dof_pos[0:3]
        app.system_camera.set_view([float(p[0]), float(p[1]), max(0.18, float(p[2]))],
                                   args.distance, -15.0, 135.0)

    def grab() -> np.ndarray:
        app.sync(data=dr)
        task = app.system_camera.capture()
        app.sync(data=dr, wait=True)
        img = task.take_image()
        if img is None:
            raise RuntimeError("capture returned no image")
        px = np.asarray(img.pixels)
        if px.shape[-1] == 4:
            px = px[..., :3]
        return np.ascontiguousarray(px, dtype=np.uint8)

    # warm-up: the first frames after launch only show sky/floor; the robot meshes appear a few frames later
    push_state()
    for i in range(args.warmup):
        px = grab()
    print(f"[warmup] {args.warmup} frames done (std={float(px.std()):.1f})", flush=True)

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", args.out],
        stdin=subprocess.PIPE,
    )
    maes, falls = [], 0
    for i in range(steps):
        r = rep.step()
        push_state()
        ff.stdin.write(grab().tobytes())
        maes.append(r["joint_mae"])
        falls += bool(r["fallen"])
        if (i + 1) % 100 == 0 or i == steps - 1:
            print(f"[{i + 1}/{steps}] joint_MAE={np.mean(maes):.4f} falls={falls}", flush=True)
    ff.stdin.close()
    ff.wait()
    app.__exit__(None, None, None)
    print("saved", args.out)


if __name__ == "__main__":
    main()
