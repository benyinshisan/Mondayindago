import numpy as np


class Policy:
    def reset(self, obs, tools):
        hold = np.asarray(tools.hold_action(), dtype=float).reshape(-1)
        self.arm = hold[4:18].copy()
        self.tick = 0
        self.settled = False

    def act(self, obs, tools):
        raw = np.asarray(tools.hold_action().copy(), dtype=float).reshape(-1)

        gl = np.asarray(obs["left_target_pos"], dtype=float)
        gr = np.asarray(obs["right_target_pos"], dtype=float)
        pl = np.asarray(obs["left_hand_pos"], dtype=float)
        pr = np.asarray(obs["right_hand_pos"], dtype=float)

        el = gl - pl
        er = gr - pr
        worst = max(float(np.linalg.norm(el)), float(np.linalg.norm(er)))

        if self.tick % 10 == 0:
            q = np.asarray(
                tools.ik(left_pos=gl, right_pos=gr), dtype=float
            ).reshape(-1)
            if q.size == 14 and np.isfinite(q).all():
                self.arm = q.copy()

        raw[4:18] = self.arm
        raw[2] = 0.74

        if self.settled:
            if worst > 0.060:
                self.settled = False
        elif worst < 0.038:
            self.settled = True

        vx = 0.0
        vy = 0.0
        if (not self.settled) and worst > 0.050:
            ex = 0.5 * (gl[0] + gr[0] - pl[0] - pr[0])
            ey = 0.5 * (gl[1] + gr[1] - pl[1] - pr[1])
            en = float(np.hypot(ex, ey))
            if en > 0.020:
                speed = min(0.075, max(0.060, 0.80 * en))
                vx = speed * ex / en
                vy = speed * ey / en

        yaw = float(obs["base_yaw"])
        c = float(np.cos(yaw))
        s = float(np.sin(yaw))
        raw[0] = c * vx + s * vy
        raw[1] = -s * vx + c * vy
        raw[3] = float(np.clip(-0.6 * yaw, -0.06, 0.06))

        self.tick += 1
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        return raw
