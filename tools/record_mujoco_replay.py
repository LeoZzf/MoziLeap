#!/usr/bin/env python3
"""Record a MuJoCo (EGL, offscreen) replay video of a SuperMimic ONNX policy.

Usage:
  MUJOCO_GL=egl python tools/record_mujoco_replay.py \
      --onnx rl/runs/hiphop_demo/20261215_192710/policy.onnx \
      --motion rl/tasks/supermimic/motion_reference/hiphop_demo/hiphop_demo.npz \
      --out /home/kent/mozi_rl/replay_hiphop_mujoco.mp4
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from tools import sim2sim as S  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--delay-ms", type=float, default=24.0)
    ap.add_argument("--steps", type=int, default=0)
    args = ap.parse_args()

    import mujoco

    bundle = S.SuperMimicOnnxBundle(Path(args.onnx), motion_npz=Path(args.motion))
    sim = S.MoziSuperMimicSim2Sim(
        bundle,
        REPO_ROOT / "model/mjcf/robot_moziv1.1.xml",
        REPO_ROOT / "bam/hd1910M.json",
        delay_ms=args.delay_ms,
    )
    steps = args.steps if args.steps > 0 else bundle.num_frames

    sim.model.vis.global_.offwidth = max(int(sim.model.vis.global_.offwidth), args.width)
    sim.model.vis.global_.offheight = max(int(sim.model.vis.global_.offheight), args.height)

    ctx = mujoco.GLContext(args.width, args.height)
    ctx.make_current()
    renderer = mujoco.Renderer(sim.model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.distance = 1.05
    cam.elevation = -15.0
    cam.azimuth = 135.0

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", args.out],
        stdin=subprocess.PIPE,
    )
    maes, falls = [], 0
    for i in range(steps):
        info = sim.step()
        pos = sim.data.xpos[sim.trunk_id]
        cam.lookat[0] = pos[0]
        cam.lookat[1] = pos[1]
        cam.lookat[2] = max(0.18, pos[2])
        renderer.update_scene(sim.data, camera=cam)
        ff.stdin.write(renderer.render().tobytes())
        maes.append(float(info["joint_mae_rad"]))
        falls += bool(info["fallen"])
        if (i + 1) % 100 == 0 or i == steps - 1:
            print(f"[{i+1}/{steps}] joint_MAE={np.mean(maes):.4f} falls={falls}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("saved", args.out)


if __name__ == "__main__":
    main()
