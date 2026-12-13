import numpy as np


class Policy:
    def reset(self, obs, tools):
        self.tick = 0
        self.ik_tick = 0
        self.left_arm_qpos = None
        self.right_arm_qpos = None
        self.stable_count = 0
        self.done = False

    def act(self, obs, tools):
        self.tick = obs["t"]

        if self.done:
            return tools.hold_action().copy()

        left_target = np.array(obs["left_target_pos"], dtype=np.float64)
        right_target = np.array(obs["right_target_pos"], dtype=np.float64)

        # Update IK every 10 ticks to handle arm tracking lag, cache results
        if self.tick - self.ik_tick >= 10:
            self.ik_tick = self.tick
            ik_result = tools.ik(left_pos=left_target, right_pos=right_target)
            self.left_arm_qpos = ik_result[:7].astype(np.float64)
            self.right_arm_qpos = ik_result[7:].astype(np.float64)

        # Current wrist positions
        left_hand = np.array(obs["left_hand_pos"], dtype=np.float64)
        right_hand = np.array(obs["right_hand_pos"], dtype=np.float64)

        # Distance to targets
        left_dist = float(np.linalg.norm(left_hand - left_target))
        right_dist = float(np.linalg.norm(right_hand - right_target))

        # Track consecutive ticks within 0.05 m of both targets
        if left_dist < 0.05 and right_dist < 0.05:
            self.stable_count += 1
        else:
            self.stable_count = 0

        # Build action starting from hold pattern
        action = tools.hold_action().copy()

        # Conservative base motion: forward velocity at balance controller threshold
        action[0] = 0.05   # forward velocity (m/s, at 0.055 m/s "stand still" boundary)
        action[1] = 0.0     # lateral velocity
        action[2] = 0.74    # absolute pelvis height (normal 0.74)
        action[3] = 0.0     # yaw rate

        # Set arm angle targets (persist across ticks due to tracking lag)
        if self.left_arm_qpos is not None:
            action[4:11] = self.left_arm_qpos   # 7 left arm angles
        if self.right_arm_qpos is not None:
            action[11:18] = self.right_arm_qpos  # 7 right arm angles

        # Close grippers to help stabilize wrist position
        action[18] = 1.0   # left gripper close
        action[19] = 1.0   # right gripper close

        # Check if 50 consecutive ticks of being within target reached
        if self.stable_count >= 50:
            self.done = True

        return action
