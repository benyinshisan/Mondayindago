"""Phase 1 end-to-end smoke benchmark for BiGym 2.0 + Indago wrapper."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from indago_bigym import (
    ConfigurableBiGymWrapper,
    FailureSeverity,
    pick_box_space,
    reach_target_dual_space,
)


def _disk_free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 2)


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        return out.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_reach_state_benchmark() -> dict[str, object]:
    space = reach_target_dual_space("envelope", include_robot_pose=False)
    wrapper = ConfigurableBiGymWrapper(
        "reach_target_dual",
        config_space=space,
        camera_keys=(),
        episode_length=2000,
    )
    rng = np.random.default_rng(0)
    reset_times: list[float] = []
    warm_step_times: list[float] = []
    max_target_err = 0.0
    try:
        neutral = wrapper.neutral_action()
        for ep in range(3):
            cfg = space.sample(1, rng=rng)[0]
            t0 = time.perf_counter()
            ts, info = wrapper.reset(seed=100 + ep, config=cfg)
            reset_times.append(time.perf_counter() - t0)
            assert info["spawn_clear"]
            assert np.all(np.isfinite(ts.low_dim_obs))

            left_exp = wrapper.inner_env.targets[0].config.reset_position + cfg[:3]
            right_exp = wrapper.inner_env.targets[1].config.reset_position + cfg[3:6]
            err = max(
                float(np.linalg.norm(wrapper.inner_env.targets[0].get_position() - left_exp)),
                float(np.linalg.norm(wrapper.inner_env.targets[1].get_position() - right_exp)),
            )
            max_target_err = max(max_target_err, err)

            t1 = time.perf_counter()
            for _ in range(100):
                wrapper.step(neutral)
            dt = time.perf_counter() - t1
            if ep >= 1:
                warm_step_times.append(dt)
    finally:
        wrapper.close()

    warm_fps = 200.0 / float(np.sum(warm_step_times))
    warm_reset_ms = float(np.mean(reset_times[1:]) * 1000.0)
    # 100 episodes x 100 outer steps (2s sim) extrapolated from warm throughput
    est_100ep_sec = 100.0 * (warm_reset_ms / 1000.0 + 100.0 / warm_fps)
    return {
        "episodes": 3,
        "steps_per_episode": 100,
        "cold_reset_ms": round(reset_times[0] * 1000.0, 2),
        "warm_reset_ms": round(warm_reset_ms, 2),
        "warm_outer_fps": round(warm_fps, 2),
        "sim_realtime_factor": round(warm_fps / 50.0, 2),
        "est_100ep_100steps_sec": round(est_100ep_sec, 1),
        "max_target_injection_err_m": round(max_target_err, 6),
    }


def run_pick_box_camera_benchmark() -> dict[str, object]:
    space = pick_box_space("envelope")
    wrapper = ConfigurableBiGymWrapper(
        "pick_box",
        config_space=space,
        camera_keys=("head",),
        episode_length=1600,
    )
    rng = np.random.default_rng(7)
    warm_step_times: list[float] = []
    max_xy_err = 0.0
    rgb_shape: tuple[int, ...] = ()
    try:
        neutral = wrapper.neutral_action()
        for ep in range(2):
            cfg = np.array([0.08, -0.08, 0.6, 0.0, 0.0, 0.0], dtype=np.float64) if ep == 0 else space.sample(1, rng=rng)[0]
            # Keep sampled box offset inside table top for stable spawn check
            cfg[0] = float(np.clip(cfg[0], -0.06, 0.12))
            cfg[1] = float(np.clip(cfg[1], -0.12, 0.12))
            ts, _ = wrapper.reset(seed=200 + ep, config=cfg)
            rgb_shape = tuple(np.asarray(ts.rgb_obs).shape)
            box_xy = np.asarray(wrapper.inner_env.box.get_position()[:2], dtype=np.float64)
            expected_xy = np.asarray(wrapper.inner_env._BOX_POS[:2], dtype=np.float64) + cfg[:2]
            max_xy_err = max(max_xy_err, float(np.linalg.norm(box_xy - expected_xy)))

            t1 = time.perf_counter()
            for _ in range(80):
                wrapper.step(neutral)
            dt = time.perf_counter() - t1
            if ep >= 1:
                warm_step_times.append(dt)
    finally:
        wrapper.close()

    warm_fps = 80.0 / float(np.sum(warm_step_times))
    return {
        "episodes": 2,
        "steps_per_episode": 80,
        "rgb_obs_shape": list(rgb_shape),
        "warm_outer_fps": round(warm_fps, 2),
        "max_post_warmup_box_xy_err_m": round(max_xy_err, 4),
    }


def run_fall_and_mp4_smoke(video_dir: Path) -> dict[str, object]:
    space = reach_target_dual_space("envelope", include_robot_pose=False)
    wrapper = ConfigurableBiGymWrapper(
        "reach_target_dual",
        config_space=space,
        camera_keys=(),
        episode_length=6000,
    )
    video_dir.mkdir(parents=True, exist_ok=True)
    reach_mp4 = video_dir / "smoke_reach_envelope.mp4"
    fall_mp4 = video_dir / "smoke_fall_detection.mp4"

    try:
        # 1. Far-low asymmetric reach envelope rollout
        far_low_cfg = np.array([0.16, -0.12, -0.16, 0.16, 0.12, 0.12], dtype=np.float64)
        wrapper.reset(seed=42, config=far_low_cfg)
        neutral = wrapper.neutral_action()
        frames = [wrapper.render_frame(640, 480, camera="external")]
        for step_idx in range(120):
            act = neutral.copy()
            # Gentle sinusoidal arm probe
            act[4:] = np.clip(0.35 * np.sin(0.08 * step_idx), -1.0, 1.0)
            wrapper.step(act)
            frames.append(wrapper.render_frame(640, 480, camera="external"))
        reach_summary = wrapper.episode_summary()
        wrapper.export_mp4(frames, reach_mp4, fps=50)

        # 2. Destabilizing pelvis disturbance rollout to verify native GR00T-WBC fall latch
        wrapper.reset(seed=99, config=far_low_cfg)
        fall_frames = [wrapper.render_frame(640, 480, camera="external")]
        model = wrapper.inner_env.model
        data = wrapper.inner_env.data
        pelvis_id = next(
            i
            for i in range(model.nbody)
            if (model.body(i).name or "").endswith("pelvis")
        )
        fell_step: int | None = None
        for step_idx in range(250):
            act = neutral.copy()
            # Brief external bump on pelvis (steps 15..30) while reaching far-low
            act[4:] = np.clip(0.8 * np.sin(0.2 * step_idx), -1.0, 1.0)
            if 15 <= step_idx < 30:
                data.xfrc_applied[pelvis_id, 0] = 350.0
                data.xfrc_applied[pelvis_id, 4] = 40.0
            else:
                data.xfrc_applied[pelvis_id, :] = 0.0
            wrapper.step(act)
            fall_frames.append(wrapper.render_frame(640, 480, camera="external"))
            if wrapper.loco_env.episode_fell() and fell_step is None:
                fell_step = step_idx + 1
                data.xfrc_applied[pelvis_id, :] = 0.0
                # Capture 25 post-fall frames for visual clarity then stop
                for _ in range(25):
                    wrapper.step(act)
                    fall_frames.append(wrapper.render_frame(640, 480, camera="external"))
                break
        data.xfrc_applied[pelvis_id, :] = 0.0
        fall_summary = wrapper.episode_summary()
        wrapper.export_mp4(fall_frames, fall_mp4, fps=50)
    finally:
        wrapper.close()

    assert fall_summary["fell"] is True, f"Expected fell=True, got {fall_summary}"
    assert fall_summary["severity"] == int(FailureSeverity.FALL)
    return {
        "reach_envelope_frames": len(frames),
        "reach_envelope_mp4_kb": round(reach_mp4.stat().st_size / 1024.0, 1),
        "reach_envelope_termination": reach_summary["termination"],
        "fall_detected": bool(fall_summary["fell"]),
        "fall_severity": int(fall_summary["severity"]),
        "fall_step": fell_step,
        "fall_max_tilt_rad": round(float(fall_summary["max_tilt_rad"]), 3),
        "fall_min_pelvis_z": round(float(fall_summary["min_pelvis_z"]), 3),
        "fall_frames": len(fall_frames),
        "fall_mp4_kb": round(fall_mp4.stat().st_size / 1024.0, 1),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results" / "bigym2" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = repo_root / "data" / "bigym2" / "smoke"

    reach_bench = run_reach_state_benchmark()
    pick_bench = run_pick_box_camera_benchmark()
    fall_smoke = run_fall_and_mp4_smoke(video_dir)

    report = {
        "gpu": _gpu_name(),
        "root_free_gb": _disk_free_gb(Path("/")),
        "kuorong_free_gb": _disk_free_gb(Path("/mnt/kuorong")),
        "reach_state_only": reach_bench,
        "pick_box_head_camera": pick_bench,
        "fall_and_mp4": fall_smoke,
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# Phase 1 BiGym 2.0 冒烟测速与端到端验证报告",
            "",
            f"- **GPU**: {report['gpu']}",
            f"- **磁盘剩余空间**: `/` = {report['root_free_gb']} GB；`/mnt/kuorong` = {report['kuorong_free_gb']} GB",
            "",
            "## 1. 性能基准",
            "",
            "| 场景 | 模式 | 冷启动 Reset (ms) | 热 Reset (ms) | 热外环 FPS (50 Hz=1.0x) | 推算 100 集×100 步耗时 |",
            "|---|---|---:|---:|---:|---:|",
            f"| `reach_target_dual` | 无相机状态空间 + GR00T-WBC | {reach_bench['cold_reset_ms']} | {reach_bench['warm_reset_ms']} | {reach_bench['warm_outer_fps']} ({reach_bench['sim_realtime_factor']}×) | {reach_bench['est_100ep_100steps_sec']} s |",
            f"| `pick_box` | 单头部 RGB (`head`) + 6D 配置注入 | — | — | {pick_bench['warm_outer_fps']} | — |",
            "",
            "## 2. 配置注入、摔倒捕获与 MP4 导出验证",
            "",
            f"- `reach_target_dual` 目标坐标注入最大偏差: **{reach_bench['max_target_injection_err_m']} m**",
            f"- `pick_box` 热身后箱子平面偏移偏差: **{pick_bench['max_post_warmup_box_xy_err_m']} m**（RGB obs shape: `{pick_bench['rgb_obs_shape']}`）",
            f"- `GR00T-WBC` 原生摔倒锁存验证: `fell={fall_smoke['fall_detected']}`, `severity={fall_smoke['fall_severity']}`, 触发步数 `step={fall_smoke['fall_step']}`, 最大倾角 `{fall_smoke['fall_max_tilt_rad']} rad`, 最低骨盆高度 `{fall_smoke['fall_min_pelvis_z']} m`",
            f"- MP4 导出: `data/bigym2/smoke/smoke_reach_envelope.mp4` ({fall_smoke['reach_envelope_mp4_kb']} KB), `data/bigym2/smoke/smoke_fall_detection.mp4` ({fall_smoke['fall_mp4_kb']} KB)",
            "",
        ]
    )
    (out_dir / "smoke_report.md").write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
