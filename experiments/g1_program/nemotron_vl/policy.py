import numpy as np


class Policy:
    def __init__(self):
        self.left_target = np.zeros(3, dtype=float)
        self.right_target = np.zeros(3, dtype=float)
        self.ik_cache = None
        self.ticks_since_ik = 0
        self.success_ticks = 0

    def reset(self, obs, tools):
        self.left_target = np.array(obs["left_target_pos"], dtype=float).reshape(3).copy()
        self.right_target = np.array(obs["right_target_pos"], dtype=float).reshape(3).copy()
        self.ik_cache = None
        self.ticks_since_ik = 10
        self.success_ticks = 0

    def act(self, obs, tools):
        raw = np.asarray(tools.hold_action().copy(), dtype=float).reshape(-1)
        if raw.size != 20:
            raw = np.zeros(20, dtype=float)

        base_pos = np.array(obs["base_pos"], dtype=float).reshape(3)
        base_yaw = float(obs["base_yaw"])
        lh = np.array(obs["left_hand_pos"], dtype=float).reshape(3)
        rh = np.array(obs["right_hand_pos"], dtype=float).reshape(3)

        lt = self.left_target
        rt = self.right_target

        le = float(np.linalg.norm(lh - lt))
        re = float(np.linalg.norm(rh - rt))
        if le < 0.05 and re < 0.05:
            self.success_ticks += 1
        else:
            self.success_ticks = 0

        # Refresh IK sparingly and cache; commands stay stable between updates.
        if self.ik_cache is None or self.ticks_since_ik >= 10:
            ik = tools.ik(left_pos=lt, right_pos=rt)
            self.ik_cache = np.asarray(ik, dtype=float).reshape(-1)
            self.ticks_since_ik = 0
        self.ticks_since_ik += 1

        ik = self.ik_cache[:14] if self.ik_cache.size >= 14 else np.zeros(14, dtype=float)
        raw[4:18] = ik

        # Both wrists on target for 50 consecutive ticks: hold and stop.
        if self.success_ticks >= 50:
            raw[0] = 0.0
            raw[1] = 0.0
            raw[2] = 0.74
            raw[3] = 0.0
            return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        # Conservative base motion toward the target midpoint (world -> body frame).
        mid = 0.5 * (lt + rt)
        goal_xy = np.array([float(np.clip(mid[0], 0.2, 0.55)), float(np.clip(mid[1], -0.3, 0.3))])
        err = goal_xy - base_pos[:2]
        dist = float(np.linalg.norm(err))

        c = np.cos(base_yaw)
        s = np.sin(base_yaw)
        body_err = np.array([c * err[0] + s * err[1], -s * err[0] + c * err[1]])

        if dist > 0.025:
            speed = min(0.10, 0.6 * dist)
            vel = (body_err / dist) * speed
            # Frozen balance controller treats < 0.055 m/s as stand still.
            if float(np.linalg.norm(vel)) < 0.06:
                vel = (body_err / dist) * 0.06
        else:
            vel = np.zeros(2)

        raw[0] = float(vel[0])
        raw[1] = float(vel[1])
        raw[2] = 0.74
        raw[3] = 0.0

        return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
