import unittest

import numpy as np

from deploy.dd24_policy_core import Core


class FakePolicy:
    def __init__(self, target_motion):
        self.meta = {
            "target_motion": target_motion,
            "sweep_amplitude_m": 0.25,
            "sweep_frequency_hz": 0.1,
            "flow_height_range": (0.08, 4.0),
            "flow_max_rate": 2.0,
            "tof_names": ["down", "up", "front", "left", "right"],
            "tof_min_range": 0.01,
            "tof_max_range": 4.0,
            "ctbr_max_rates": [2.5, 2.5, 1.5],
            "obs_history": 8,
            "policy_hz": 50.0,
            "ctbr_thrust_center": 0.27,
            "ctbr_thrust_span": 0.20,
        }
        self.last_obs = None

    def __call__(self, obs):
        self.last_obs = obs
        return np.full(4, 0.5)


class SweepPolicyCoreTests(unittest.TestCase):
    def make_core(self, target_motion):
        policy = FakePolicy(target_motion)
        core = Core(policy, target_height=1.0)
        core.on_imu(0.0, [0, 0, 9.81], [0, 0, 0], [0, 0, 0, 1])
        core.on_tof(0.0, "down", 1.0, 4.0)
        return core, policy

    def test_sweep_frame_contains_reference_and_flow_odometry(self):
        core, policy = self.make_core("sweep")
        core.flow = (0.0, 0.0, 0.1, 1.0)
        first = core.tick(0.0, active=True)
        self.assertEqual(len(first.frame), 26)
        np.testing.assert_allclose(first.frame[22:24], [0.0, 0.0], atol=1e-8)
        self.assertAlmostEqual(first.frame[25], 0.25 * 2 * np.pi * 0.1)

        core.on_imu(0.02, [0, 0, 9.81], [0, 0, 0], [0, 0, 0, 1])
        core.on_tof(0.02, "down", 1.0, 4.0)
        core.flow = (0.02, 0.0, 0.1, 1.0)
        second = core.tick(0.02, active=True)
        expected_left_error = 0.25 * np.sin(2 * np.pi * 0.1 * 0.02) - 0.1 * 0.02
        self.assertAlmostEqual(second.frame[23], expected_left_error, places=6)
        self.assertEqual(policy.last_obs.shape, (8 * 26,))

    def test_stationary_hover_frame_layout_is_unchanged(self):
        core, policy = self.make_core("hover")
        frame = core.build_frame(0.0)
        self.assertEqual(len(frame), 22)
        self.assertEqual(core.H * len(frame), 176)
        self.assertEqual(policy.meta["target_motion"], "hover")


if __name__ == "__main__":
    unittest.main()
