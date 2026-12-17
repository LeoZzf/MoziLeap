#!/usr/bin/env python3
"""Cross-engine Sim2Sim: replay a mozi-supermimic-v1 ONNX policy in MotrixSim (Motphys).

This mirrors the observation / action / actuator contract of tools/sim2sim.py (MuJoCo):

  obs (944) = [proprio history 8 x 63, term-major]
              [ command window 10 x (joint_pos 19 + joint_vel 19) ]
              [ motion_anchor_ori_b, 10 x 6D rotation ]
  action (19) -> q_target = clip(default + action_scale * clip(action, +-3), joint_limits)
              -> policy order to tree order
              -> 6 x 4 ms (24 ms) delay queue
              -> BAM M6 HD1910M motor law (duty / back-EMF / voltage sag)
              -> motor torque on the MotrixSim actuators
  physics: MotrixSim, timestep 0.004 s, 5 substeps per 0.02 s policy step.

Usage (inside the mozi_train conda env or MotrixLab venv with onnxruntime):
  python tools/motrix_sim2sim.py --motion_name hiphop_demo
  python tools/motrix_sim2sim.py --motion_name hiphop_demo --motion <other.npz>   # zero-shot
  python tools/motrix_sim2sim.py --onnx <policy.onnx> --motion <motion.npz> --steps 300 --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DT = 0.004
DECIMATION = 5
POLICY_DT = 0.02
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5

# BAM M6 HD1910M defaults (see tools/sim2sim.py and bam/hd1910M.json)
VIN_NOMINAL = 7.7
VIN_DROP_GAIN = 0.12
VIN_MIN = 7.0
ERROR_GAIN = 0.166
MAX_PWM = 0.97


# ---------------------------------------------------------------------------
# Rotation helpers (same conventions as tools/sim2sim.py: quats are wxyz)
# ---------------------------------------------------------------------------
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def rot_z_mats(yaws: np.ndarray) -> np.ndarray:
    c = np.cos(yaws)
    s = np.sin(yaws)
    R = np.zeros((len(yaws), 3, 3), dtype=np.float64)
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1.0
    return R


def relative_ori_rot6d(
    root_mat: np.ndarray,
    target_quats: np.ndarray,
    yaw_shifts: np.ndarray | None = None,
    *,
    yaw_align: str = "none",
) -> np.ndarray:
    """Target anchor orientations expressed relative to the base, as N flattened 6D rotations.

    yaw_align="current": align the reference's first yaw to the robot's current heading (heading-free),
    same as tools/sim2sim.py relative_ori_rot6d.
    """
    tgt_mats = quat_to_mat(target_quats)
    eff = None if yaw_shifts is None else np.asarray(yaw_shifts, dtype=np.float64).copy()
    if yaw_align == "current":
        yaw_r = float(np.arctan2(root_mat[1, 0], root_mat[0, 0]))
        yaw_0 = yaw_from_quat(target_quats[0]) + (float(eff[0]) if eff is not None else 0.0)
        base = np.zeros(len(target_quats), dtype=np.float64) if eff is None else eff
        eff = base + (yaw_r - yaw_0)
    elif yaw_align != "none":
        raise ValueError(f"Unsupported yaw_align={yaw_align!r}")
    if eff is not None:
        tgt_mats = np.einsum("nij,njk->nik", rot_z_mats(eff), tgt_mats)
    rel_mats = np.einsum("ij,njk->nik", root_mat.T, tgt_mats)
    return rel_mats[:, :, :2].reshape(-1).astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX policy bundle (metadata contract, same as tools/sim2sim.py)
# ---------------------------------------------------------------------------
class PolicyBundle:
    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.meta = dict(self.session.get_modelmeta().custom_metadata_map)
        m = self.meta
        self.joint_names = tuple(m["joint_names"].split(","))
        self.action_joint_names = tuple(m["action_joint_names"].split(","))
        self.tree_joint_names = tuple(m["tree_joint_names"].split(","))
        self.body_names = tuple(m["body_names"].split(","))
        self.anchor_body_idx = self.body_names.index(m.get("anchor_body_name", "trunk"))
        self.history_length = int(m["history_length"])
        self.term_widths = [int(w) for w in json.loads(m["term_widths"])]
        self.input_dim = int(m["input_dim"])
        self.action_dim = int(m["action_dim"])
        self.policy_dt = float(m["policy_dt"])
        self.action_clip = float(m["action_clip"]) if m.get("action_clip") not in (None, "", "none", "None") else None
        self.joint_vel_source = m.get("joint_vel_source", "servo")
        self.anchor_ori_yaw_align = m.get("anchor_ori_yaw_align", "none")
        self.has_motion_buffers = m.get("has_motion_buffers") == "true"
        default_all = {n: float(v) for n, v in zip(self.joint_names, m["default_joint_pos"].split(","), strict=True)}
        self.default_q_action = np.array([default_all[n] for n in self.action_joint_names], dtype=np.float64)
        self.action_scale = np.array([float(x) for x in m["action_scale"].split(",")], dtype=np.float64)
        limits_map = json.loads(m["joint_limits"])
        self.action_lo = np.array([float(limits_map[n][0]) for n in self.action_joint_names])
        self.action_hi = np.array([float(limits_map[n][1]) for n in self.action_joint_names])
        self.policy_in_tree_idx = np.array(
            [self.tree_joint_names.index(n) for n in self.action_joint_names], dtype=np.int64
        )
        kp_map = {n: float(v) for n, v in zip(self.action_joint_names, m["kp_fw_per_joint"].split(","))}
        self.kp_tree = np.array([kp_map[n] for n in self.tree_joint_names], dtype=np.float64)
        self.kp_action = np.array([kp_map[n] for n in self.action_joint_names], dtype=np.float64)
        self.delay_ms = float(m.get("delay_nominal_ms", 24.0))

    def act(self, obs: np.ndarray, time_step: int) -> np.ndarray:
        feed = {"obs": obs.astype(np.float32)[None, :]}
        if self.has_motion_buffers:
            feed["time_step"] = np.array([[float(time_step)]], dtype=np.float32)
        return self.session.run(None, feed)[0][0].astype(np.float64)


def load_motion(npz_path: Path, bundle: PolicyBundle) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as d:
        jp = np.asarray(d["joint_pos"], dtype=np.float64)
        jv = np.asarray(d["joint_vel"], dtype=np.float64)
        bp = np.asarray(d["body_pos_w"], dtype=np.float64)
        bq = np.asarray(d["body_quat_w"], dtype=np.float64)
        blv = np.asarray(d["body_lin_vel_w"], dtype=np.float64)
        bav = np.asarray(d["body_ang_vel_w"], dtype=np.float64)
        if "joint_names" in d:
            src = [str(x) for x in d["joint_names"].tolist()]
            if tuple(src) != bundle.tree_joint_names:
                idx = [src.index(n) for n in bundle.tree_joint_names]
                jp, jv = jp[:, idx], jv[:, idx]
        if "body_names" in d:
            src_b = [str(x) for x in d["body_names"].tolist()]
            if tuple(src_b) != bundle.body_names:
                bidx = [src_b.index(n) for n in bundle.body_names]
                bp, bq, blv, bav = bp[:, bidx], bq[:, bidx], blv[:, bidx], bav[:, bidx]
    return {
        "joint_pos": jp, "joint_vel": jv, "body_pos_w": bp, "body_quat_w": bq,
        "body_lin_vel_w": blv, "body_ang_vel_w": bav,
    }


class BamM6Motor:
    """NumPy port of BamM6Hd1910MController.update() (voltage-mode position loop + DC motor)."""

    def __init__(self, kp_tree: np.ndarray, bam_json: dict, force_limit: float) -> None:
        self.kp = np.asarray(kp_tree, dtype=np.float64)
        self.kt = float(bam_json["kt"])
        self.R = float(bam_json["R"])
        self.max_velocity = float(bam_json.get("max_velocity", 100.0))
        self.force_limit = float(force_limit)
        self.q_target_smooth = np.zeros_like(self.kp)
        self.prev_torque = np.zeros_like(self.kp)

    def reset(self, q0: np.ndarray) -> None:
        self.q_target_smooth = np.array(q0, dtype=np.float64)
        self.prev_torque = np.zeros_like(self.kp)

    def update(self, q_target: np.ndarray, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        vin_eff = max(VIN_MIN, VIN_NOMINAL - VIN_DROP_GAIN * float(np.sum(np.abs(self.prev_torque))))
        max_step = self.max_velocity * DT
        self.q_target_smooth = np.clip(
            q_target, self.q_target_smooth - max_step, self.q_target_smooth + max_step
        )
        duty = np.clip((self.q_target_smooth - q) * self.kp * ERROR_GAIN, -MAX_PWM, MAX_PWM)
        volts = vin_eff * duty
        torque = (self.kt * volts - (self.kt ** 2) * dq) / self.R
        torque = np.clip(torque, -self.force_limit, self.force_limit)
        self.prev_torque = torque.copy()
        return torque


class MotrixReplay:
    def __init__(self, bundle: PolicyBundle, scene_xml: Path, motion: dict, bam_json: dict,
                 delay_ms: float | None = None, verbose: bool = False,
                 friction: tuple[float, float, float] | None = None) -> None:
        import motrixsim as mtx

        self.mtx = mtx
        self.bundle = bundle
        self.motion = motion
        self.verbose = verbose
        self.num_frames = int(motion["joint_pos"].shape[0])

        model = mtx.load_model(str(scene_xml))
        model.options.timestep = DT
        self.model = model
        self.data = mtx.SceneData(model)
        self.joint_names_model = tuple(model.joint_names)
        if self.joint_names_model != bundle.tree_joint_names:
            raise RuntimeError(
                "MotrixSim joint order differs from the policy tree_joint_names:\n"
                f"  model : {self.joint_names_model}\n  policy: {bundle.tree_joint_names}"
            )
        self.link_names = tuple(model.link_names)
        self.trunk_idx = self.link_names.index("trunk")

        # reference in policy order for the observation
        self.ref_joint_pos_A = motion["joint_pos"][:, bundle.policy_in_tree_idx]
        self.ref_joint_vel_A = motion["joint_vel"][:, bundle.policy_in_tree_idx]
        self.ref_anchor_quat_w = motion["body_quat_w"][:, bundle.anchor_body_idx]
        self.clip_yaw_delta = wrap_to_pi(
            yaw_from_quat(self.ref_anchor_quat_w[-1]) - yaw_from_quat(self.ref_anchor_quat_w[0])
        )

        self.delay_ms = bundle.delay_ms if delay_ms is None else float(delay_ms)
        self.delay_steps = max(0, int(round(self.delay_ms / (DT * 1000.0))))
        self.delay_q: deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)

        kt, R = float(bam_json["kt"]), float(bam_json["R"])
        self.force_limit = 8.0 * kt / R
        self.motor = BamM6Motor(bundle.kp_tree, bam_json, self.force_limit)

        self.proprio_hist: deque[np.ndarray] = deque(maxlen=bundle.history_length)
        self.last_action = np.zeros(bundle.action_dim, dtype=np.float64)
        self._prev_q_policy: np.ndarray | None = None
        self.loop_yaw_offset = 0.0
        self.reset()
        if friction is not None:
            self.set_contact_friction(friction)

    def set_contact_friction(self, friction: tuple[float, float, float]) -> None:
        """Override friction on the floor and both foot collision geoms (MuJoCo training used 0.8, 0.01, 0.0001)."""
        names = [g.name or "" for g in self.model.geoms]
        targets = [n for n in names if n and (n == "floor" or "foot" in n.lower() or "sole" in n.lower())]
        for n in targets:
            self.model.get_geom(n).set_friction_override(self.data, list(friction))
        self.friction_targets = targets

    # ---- state helpers -------------------------------------------------
    def _q_tree(self) -> np.ndarray:
        return self.data.dof_pos[7:].astype(np.float64)

    def _dq_tree(self) -> np.ndarray:
        return self.data.dof_vel[6:].astype(np.float64)

    def _R_trunk(self) -> np.ndarray:
        return self.model.get_link_rotation_mats(self.data)[self.trunk_idx].astype(np.float64)

    def current_proprio(self) -> np.ndarray:
        R = self._R_trunk()
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        ang_vel = self.data.dof_vel[3:6].astype(np.float64)  # free-joint angular velocity is body-local
        q_policy = self._q_tree()[self.bundle.policy_in_tree_idx]
        q_rel = q_policy - self.bundle.default_q_action
        if self.bundle.joint_vel_source == "encoder_fd":
            if self._prev_q_policy is None:
                dq = self._dq_tree()[self.bundle.policy_in_tree_idx]
            else:
                dq = (q_policy - self._prev_q_policy) / self.bundle.policy_dt
            self._prev_q_policy = q_policy.copy()
        else:
            dq = self._dq_tree()[self.bundle.policy_in_tree_idx]
        return np.concatenate([proj_grav, ang_vel, q_rel, dq, self.last_action]).astype(np.float32)

    def reset(self) -> None:
        m = self.motion
        a = self.bundle.anchor_body_idx
        dof_pos = np.zeros(26, dtype=np.float64)
        dof_vel = np.zeros(25, dtype=np.float64)
        dof_pos[0:3] = m["body_pos_w"][0, a]
        qw, qx, qy, qz = m["body_quat_w"][0, a]
        dof_pos[3:7] = [qx, qy, qz, qw]  # MotrixSim quaternions are xyzw
        dof_pos[7:] = m["joint_pos"][0]
        R0 = quat_to_mat(m["body_quat_w"][0, a])
        dof_vel[0:3] = m["body_lin_vel_w"][0, a]
        dof_vel[3:6] = R0.T @ m["body_ang_vel_w"][0, a]
        dof_vel[6:] = m["joint_vel"][0]
        self.data.reset(self.model, dof_pos=dof_pos, dof_vel=dof_vel, forward_kinematic=True)
        self.data.actuator_ctrls = np.zeros(len(self.bundle.tree_joint_names), dtype=np.float32)
        self.motor.reset(m["joint_pos"][0])
        self.delay_q.clear()
        q0 = m["joint_pos"][0].copy()
        for _ in range(self.delay_steps + 1):
            self.delay_q.append(q0.copy())
        self.last_action[:] = 0.0
        self._prev_q_policy = None
        self.loop_yaw_offset = 0.0
        self.time_step = 0
        s0 = self.current_proprio()
        self.proprio_hist.clear()
        for _ in range(self.bundle.history_length):
            self.proprio_hist.append(s0.copy())

    # ---- observation ---------------------------------------------------
    def build_obs(self, t: int) -> np.ndarray:
        frames = np.stack(list(self.proprio_hist), axis=0)  # (H, 63)
        chunks, off = [], 0
        for w in self.bundle.term_widths:
            chunks.append(frames[:, off:off + w].reshape(-1))
            off += w
        hist_flat = np.concatenate(chunks)

        offsets = np.arange(NUM_GOAL_FRAMES, dtype=np.int64) * GOAL_FRAME_STRIDE
        raw_t = t + offsets
        n_wraps = raw_t // self.num_frames
        idx = raw_t % self.num_frames
        yaw_shifts = self.loop_yaw_offset + n_wraps.astype(np.float64) * self.clip_yaw_delta

        qj_win = self.ref_joint_pos_A[idx]
        vj_win = self.ref_joint_vel_A[idx]
        command = np.concatenate([qj_win, vj_win], axis=-1).reshape(-1)

        ori_b = relative_ori_rot6d(
            self._R_trunk(), self.ref_anchor_quat_w[idx], yaw_shifts,
            yaw_align=self.bundle.anchor_ori_yaw_align,
        )
        obs = np.concatenate([hist_flat, command, ori_b]).astype(np.float32)
        if obs.shape[0] != self.bundle.input_dim:
            raise RuntimeError(f"obs dim {obs.shape[0]} != {self.bundle.input_dim}")
        return obs

    # ---- one policy step ----------------------------------------------
    def step(self) -> dict:
        b = self.bundle
        t = self.time_step
        obs = self.build_obs(t)
        raw = b.act(obs, t)
        action = np.clip(raw, -b.action_clip, b.action_clip) if b.action_clip is not None else raw
        q_tgt_A = np.clip(b.default_q_action + b.action_scale * action, b.action_lo, b.action_hi)
        q_tgt_tree = np.zeros(len(b.tree_joint_names), dtype=np.float64)
        q_tgt_tree[b.policy_in_tree_idx] = q_tgt_A

        for _ in range(DECIMATION):
            self.delay_q.append(q_tgt_tree.copy())
            q_cmd = self.delay_q[0]
            torque = self.motor.update(q_cmd, self._q_tree(), self._dq_tree())
            self.data.actuator_ctrls = torque.astype(np.float32)
            self.model.step(self.data)

        self.last_action = action.copy()
        self.proprio_hist.append(self.current_proprio())

        cur_q = self._q_tree()
        ref_q = self.motion["joint_pos"][t]
        joint_mae = float(np.mean(np.abs(cur_q - ref_q)))
        head_err = float(abs(cur_q[0] - ref_q[0]))
        root_z = float(self.data.dof_pos[2])
        grav_z = float((self._R_trunk().T @ np.array([0.0, 0.0, -1.0]))[2])
        fallen = bool(root_z < 0.09 or grav_z > -0.35)
        self.time_step = (t + 1) % self.num_frames if t + 1 >= self.num_frames else t + 1
        return {"frame": t, "root_z": root_z, "grav_z": grav_z, "joint_mae": joint_mae,
                "head_err": head_err, "fallen": fallen}


def main() -> None:
    p = argparse.ArgumentParser(description="MOZI SuperMimic ONNX cross-engine sim2sim in MotrixSim")
    p.add_argument("--motion_name", "-n", default=None, help="rl/runs/<motion_name>/ 下的动作名")
    p.add_argument("--run", default=None, help="可选：指定时间戳子目录")
    p.add_argument("--onnx", default=None, help="直接指定 policy.onnx")
    p.add_argument("--motion", default=None, help="参考动作 .npz（默认用已训练动作的 motion_reference）")
    p.add_argument("--scene", default=str(REPO_ROOT / "model/mjcf/scene_moziv1.1.xml"))
    p.add_argument("--bam-json", default=str(REPO_ROOT / "bam/hd1910M.json"))
    p.add_argument("--delay-ms", type=float, default=None)
    p.add_argument("--steps", type=int, default=0, help="0 = 跑完整段动作")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--friction", nargs=3, type=float, default=None, metavar=("MU", "SPIN", "ROLL"),
                   help="覆写 floor/脚底 摩擦，例如 0.8 0.01 0.0001（对齐 MuJoCo 训练设置）")
    p.add_argument("--save-trace", default=None, help="可选：保存逐步 trace（metrics + joint errors）到 npz")
    args = p.parse_args()

    if args.onnx:
        onnx_path = Path(args.onnx)
    else:
        if not args.motion_name:
            raise SystemExit("需要 --motion_name 或 --onnx")
        runs = sorted((REPO_ROOT / "rl/runs" / args.motion_name).glob("20*"))
        rd = runs[-1] if not args.run else REPO_ROOT / "rl/runs" / args.motion_name / args.run
        onnx_path = rd / "policy.onnx"

    bundle = PolicyBundle(onnx_path)
    if args.motion:
        motion_npz = Path(args.motion)
    elif args.motion_name:
        motion_npz = REPO_ROOT / "rl/tasks/supermimic/motion_reference" / args.motion_name / f"{args.motion_name}.npz"
    else:
        raise SystemExit("需要 --motion 或 --motion_name")

    motion = load_motion(motion_npz, bundle)
    bam = json.loads(Path(args.bam_json).read_text())
    rep = MotrixReplay(bundle, Path(args.scene), motion, bam, delay_ms=args.delay_ms, verbose=args.verbose,
                       friction=tuple(args.friction) if args.friction is not None else None)

    n = args.steps if args.steps > 0 else rep.num_frames
    mae_list, head_list, z_list = [], [], []
    falls, first_fall = 0, None
    trace = {"joint_mae": [], "head_err": [], "root_z": []}
    for i in range(n):
        r = rep.step()
        mae_list.append(r["joint_mae"]); head_list.append(r["head_err"]); z_list.append(r["root_z"])
        trace["joint_mae"].append(r["joint_mae"]); trace["head_err"].append(r["head_err"]); trace["root_z"].append(r["root_z"])
        if r["fallen"]:
            falls += 1
            if first_fall is None:
                first_fall = i
        if args.verbose and (i % 50 == 0 or i == n - 1):
            print(f"[step {i:4d}] joint_MAE={r['joint_mae']:.4f} head={r['head_err']:.4f} "
                  f"root_z={r['root_z']:.3f} grav_z={r['grav_z']:.2f} fallen={r['fallen']}")

    print("=" * 78)
    print(f"[MotrixSim] ONNX  : {onnx_path}")
    print(f"[MotrixSim] Motion: {motion_npz}  ({rep.num_frames} frames @ 50Hz)")
    print(f"[MotrixSim] Delay : {rep.delay_ms:.0f} ms ({rep.delay_steps} substeps), dt={DT}, decimation={DECIMATION}")
    if args.friction is not None:
        print(f"[MotrixSim] Friction override on {rep.friction_targets}: {tuple(args.friction)}")
    print(f"[MotrixSim Summary] steps={n} | falls={falls} | first_fall={first_fall} | "
          f"joint_MAE={np.mean(mae_list):.4f} rad | head_MAE={np.mean(head_list):.4f} rad | "
          f"mean_z={np.mean(z_list):.3f} m")
    print("=" * 78)

    if args.save_trace:
        np.savez(args.save_trace, **{k: np.asarray(v) for k, v in trace.items()})


if __name__ == "__main__":
    main()
