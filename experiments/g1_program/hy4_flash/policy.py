import numpy as np


class Policy:
    IK_PERIOD = 10
    HEIGHT = 0.74
    FORWARD_OFFSET = 0.30
    V_DEAD = 0.02
    V_MIN = 0.065
    V_MAX = 0.09

    def __init__(self):
        self.q_prev = None
        self.q_next = None
        self.last_ik_t = None
        self.ik_t0 = 0

    @staticmethod
    def _v3(x):
        a = np.asarray(x, dtype=np.float64).reshape(-1)
        if a.size < 3:
            a = np.pad(a, (0, 3 - a.size))
        return a[:3].copy()

    @staticmethod
    def _t(obs):
        try:
            return int(np.asarray(obs["t"]).reshape(-1)[0])
        except Exception:
            return 0

    def _compute_ik(self, obs, tools):
        lt = self._v3(obs["left_target_pos"])
        rt = self._v3(obs["right_target_pos"])
        lh = self._v3(obs["left_hand_pos"])
        rh = self._v3(obs["right_hand_pos"])

        # Small bounded correction for tracking bias/lag; stays well under tolerance.
        lg = lt + 0.25 * np.clip(lt - lh, -0.05, 0.05)
        rg = rt + 0.25 * np.clip(rt - rh, -0.05, 0.05)

        q = np.asarray(
            tools.ik(left_pos=lg, right_pos=rg), dtype=np.float64
        ).reshape(-1)
        if q.size < 14:
            q = np.pad(q, (0, 14 - q.size))
        return q[:14].copy()

    def _alpha(self, t):
        a = (t - self.ik_t0) / float(self.IK_PERIOD)
        return float(np.clip(a, 0.0, 1.0))

    def reset(self, obs, tools):
        self.q_prev = None
        self.q_next = None
        self.last_ik_t = None
        self.ik_t0 = 0

        t = self._t(obs)
        q = self._compute_ik(obs, tools)
        self.q_prev = q.copy()
        self.q_next = q.copy()
        self.ik_t0 = t
        self.last_ik_t = t

    def act(self, obs, tools):
        raw = np.asarray(tools.hold_action(), dtype=np.float64).copy().reshape(-1)
        if raw.size < 20:
            raw = np.pad(raw, (0, 20 - raw.size))
        elif raw.size > 20:
            raw = raw[:20]

        raw[2] = self.HEIGHT
        raw[3] = 0.0

        t = self._t(obs)

        # World-frame base goal: stand a comfortable distance in front of the
        # midpoint of the two targets, centred between them.
        lt = self._v3(obs["left_target_pos"])
        rt = self._v3(obs["right_target_pos"])
        mid = 0.5 * (lt + rt)
        goal = np.array([mid[0] - self.FORWARD_OFFSET, mid[1]], dtype=np.float64)

        base = np.asarray(obs["base_pos"], dtype=np.float64).reshape(-1)
        if base.size < 2:
            base = np.pad(base, (0, 2 - base.size))
        base = base[:2]

        yaw_arr = np.asarray(obs["base_yaw"], dtype=np.float64).reshape(-1)
        yaw = float(yaw_arr[0]) if yaw_arr.size else 0.0
        c, s = float(np.cos(yaw)), float(np.sin(yaw))

        err = goal - base
        e_local = np.array(
            [c * err[0] + s * err[1], -s * err[0] + c * err[1]],
            dtype=np.float64,
        )

        d = float(np.linalg.norm(e_local))
        if d < self.V_DEAD:
            v_local = np.zeros(2, dtype=np.float64)
        else:
            v_local = 0.65 * e_local
            vn = float(np.linalg.norm(v_local))
            if vn > self.V_MAX:
                v_local *= self.V_MAX / vn
            elif vn < self.V_MIN:
                v_local *= self.V_MIN / max(vn, 1e-12)

        raw[0] = float(v_local[0])
        raw[1] = float(v_local[1])

        # Sparse IK with linear interpolation between updates for smooth arms.
        need_ik = (
            self.last_ik_t is None
            or (t - self.last_ik_t) >= self.IK_PERIOD
            or t < self.last_ik_t
        )
        if need_ik:
            if self.q_prev is None:
                cur = None
            else:
                a = self._alpha(t)
                cur = self.q_prev * (1.0 - a) + self.q_next * a

            new_q = self._compute_ik(obs, tools)
            self.q_prev = cur.copy() if cur is not None else new_q.copy()
            self.q_next = new_q.copy()
            self.ik_t0 = t
            self.last_ik_t = t

        a = self._alpha(t)
        arm = self.q_prev * (1.0 - a) + self.q_next * a
        raw[4:18] = arm

        return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float64, copy=False
        )
