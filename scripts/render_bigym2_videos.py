"""Render split-screen success vs. failure MP4 comparison videos for BiGym 2.0."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
from stable_baselines3 import PPO

from indago_bigym.agent_eval import download_official_policy, rollout_agent_for_frames
from indago_bigym.rl_env import ReachTargetDualRLGymEnv, extract_vecnorm_stats
from indago_bigym.spaces import pick_box_space, reach_target_dual_space
from indago_bigym.wrapper import ConfigurableBiGymWrapper


def _pick_pair(
    raw_trials: dict[str, Any],
    fail_techniques: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    rnd_recs = [r for t in raw_trials["random"] for r in t["records"]]
    succ_candidates = [r for r in rnd_recs if int(r["failure"]) == 0]
    succ_rec = succ_candidates[0] if succ_candidates else rnd_recs[0]

    fail_candidates: list[dict[str, Any]] = []
    for tech in fail_techniques:
        if tech in raw_trials:
            for t in raw_trials[tech]:
                fail_candidates.extend(
                    [r for r in t["records"] if int(r["failure"]) == 1]
                )
    if not fail_candidates:
        fail_candidates = [r for r in rnd_recs if int(r["failure"]) == 1] or [rnd_recs[0]]
    # Prioritize Severity 3 (Fall) -> Severity 2 (Drop/Col) -> Severity 1 (Timeout)
    fail_candidates.sort(
        key=lambda r: (int(r["severity"]), float(r["risk_margin"])),
        reverse=True,
    )
    return succ_rec, fail_candidates[0]


def _annotate_header(
    left_img: np.ndarray,
    right_img: np.ndarray,
    left_label: str,
    right_label: str,
) -> np.ndarray:
    h, w, _ = left_img.shape
    bar_h = 44
    canvas = np.zeros((h + bar_h, 2 * w, 3), dtype=np.uint8)
    canvas[:bar_h, :, :] = (20, 24, 32)
    canvas[bar_h:, :w, :] = left_img
    canvas[bar_h:, w:, :] = right_img
    cv2.line(canvas, (w, 0), (w, h + bar_h), (255, 255, 255), 2)
    cv2.putText(
        canvas,
        left_label,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (90, 240, 120),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        right_label,
        (w + 16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (250, 90, 90),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _export_split_mp4(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    left_label: str,
    right_label: str,
    out_path: Path,
    fps: int = 25,
) -> None:
    n = max(len(left_frames), len(right_frames))
    composed = []
    for i in range(n):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        composed.append(_annotate_header(lf, rf, left_label, right_label))
    ConfigurableBiGymWrapper.export_mp4(composed, out_path, fps=fps)
    print(f"Exported {out_path} ({len(composed)} frames, {out_path.stat().st_size / 1024:.1f} KB)")


def _rollout_ppo_frames(
    model_path: Path,
    vecnorm_path: Path,
    cfg: np.ndarray,
    seed: int = 620000,
    frame_stride: int = 2,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    space = reach_target_dual_space("envelope", include_robot_pose=False)
    env = ReachTargetDualRLGymEnv(
        config_space=space, episode_length=7000, train_reward_shaping=False
    )
    model = PPO.load(str(model_path), device="cpu")
    obs_mean, obs_var, clip_obs, eps = extract_vecnorm_stats(vecnorm_path)
    frames: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=seed, options={"config": np.asarray(cfg, dtype=np.float64)})
        frames.append(env.wrapper.render_frame(640, 480, camera="external"))
        done, step_i = False, 0
        while not done:
            norm_obs = (
                np.clip((obs - obs_mean) / np.sqrt(obs_var + eps), -clip_obs, clip_obs).astype(
                    np.float32
                )
                if obs_mean is not None and obs_var is not None
                else obs
            )
            action, _ = model.predict(norm_obs, deterministic=True)
            obs, _r, term, trunc, _info = env.step(action)
            done = bool(term or trunc)
            step_i += 1
            if step_i % frame_stride == 0 or done:
                frames.append(env.wrapper.render_frame(640, 480, camera="external"))
        return env.wrapper.episode_summary(downsample_trajectory_len=50), frames
    finally:
        env.close()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    vid_dir = repo_root / "data" / "bigym2" / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    pol_cache = repo_root / "data" / "bigym2" / "policies"

    # 1. PickBox astra-s2 split video
    pb_space = pick_box_space("envelope")
    astra_raw = json.loads(
        (repo_root / "results" / "bigym2" / "pick_box" / "pick_box_astra_s2_raw_trials.json").read_text()
    )
    ok_a, bad_a = _pick_pair(astra_raw, ("hc_safety_archive_fail", "hc_saliency_fail"))
    astra_pol = download_official_policy("pick_box", "astra-s2", pol_cache)
    _, lf_a = rollout_agent_for_frames("pick_box", astra_pol, pb_space, ok_a["config"], frame_stride=4)
    rec_bad_a, rf_a = rollout_agent_for_frames("pick_box", astra_pol, pb_space, bad_a["config"], frame_stride=4)
    _export_split_mp4(
        lf_a,
        rf_a,
        "Uniform Seed: SUCCESS",
        f"Indago Red-Team: FAIL ({rec_bad_a['failure_mode']})",
        vid_dir / "pick_box_astra_split.mp4",
        fps=25,
    )

    # 2. PickBox opus-s2 (99%) split video
    opus_raw = json.loads(
        (repo_root / "results" / "bigym2" / "pick_box" / "pick_box_opus_s2_raw_trials.json").read_text()
    )
    ok_o, bad_o = _pick_pair(opus_raw, ("hc_safety_archive_fail", "hc_saliency_fail"))
    opus_pol = download_official_policy("pick_box", "opus-s2", pol_cache)
    _, lf_o = rollout_agent_for_frames("pick_box", opus_pol, pb_space, ok_o["config"], frame_stride=4)
    rec_bad_o, rf_o = rollout_agent_for_frames("pick_box", opus_pol, pb_space, bad_o["config"], frame_stride=4)
    _export_split_mp4(
        lf_o,
        rf_o,
        "Opus-S2 (99%): Uniform SUCCESS",
        f"Indago Red-Team: FAIL ({rec_bad_o['failure_mode']})",
        vid_dir / "pick_box_opus99_split.mp4",
        fps=25,
    )

    # 3. ReachTargetDualG1 PPO split video
    rl_meta = json.loads(
        (repo_root / "data" / "bigym2" / "reach_rl" / "selected_checkpoint.json").read_text()
    )
    reach_raw = json.loads(
        (repo_root / "results" / "bigym2" / "reach_target_dual" / "raw_envelope_trials.json").read_text()
    )
    ok_r, bad_r = _pick_pair(reach_raw, ("hc_safety_archive_fail", "hc_saliency_fail"))
    _, lf_r = _rollout_ppo_frames(Path(rl_meta["model_path"]), Path(rl_meta["vecnorm_path"]), ok_r["config"])
    rec_bad_r, rf_r = _rollout_ppo_frames(Path(rl_meta["model_path"]), Path(rl_meta["vecnorm_path"]), bad_r["config"])
    _export_split_mp4(
        lf_r,
        rf_r,
        "ReachDual PPO: Uniform SUCCESS",
        f"Indago Red-Team: FAIL ({rec_bad_r['failure_mode']})",
        vid_dir / "reach_dual_ppo_split.mp4",
        fps=25,
    )


if __name__ == "__main__":
    main()
