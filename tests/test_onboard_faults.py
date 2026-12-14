"""Offline regression tests. No robot, camera, model files or network required."""

from __future__ import annotations

import sys
import unittest
import tempfile
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.sim2real import deploy_g1_onboard as app
from scripts.sim2real import fastlio_udp_bridge as lio
from scripts.sim2real.kinematics_np import G1_ISAACLAB_BFS_JOINT_NAMES

Q = np.zeros(29)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
G = np.array([0.0, 0.0, -1.0])


class ControlFaults(unittest.TestCase):
    def guard(self, **overrides):
        guard = app.SafetyGuard(
            app.SafetyConfig(startup_ramp_sec=0),
            default_q_sdk=Q,
            kp_sdk=Q + 40,
            kd_sdk=Q + 2,
            soft_lower_sdk=Q - 1,
            soft_upper_sdk=Q + 1,
        )
        args = dict(
            now_sec=1.0,
            last_lowstate_sec=1.0,
            q_measured_sdk=Q,
            qd_measured_sdk=Q,
            proj_grav_pelvis=G,
            pelvis_height_fk_m=0.75,
            q_policy_target_sdk=Q,
        )
        return guard.filter_command(**{**args, **overrides})

    def test_nonfinite_input_finite_damping(self):
        for field, value in [
            ("qd_measured_sdk", Q + np.nan),
            ("proj_grav_pelvis", G + np.nan),
            ("pelvis_height_fk_m", np.nan),
            ("q_measured_sdk", Q + np.nan),
            ("last_lowstate_sec", np.nan),
        ]:
            with self.subTest(field=field):
                c = self.guard(**{field: value})
                self.assertEqual(c.mode, "DAMPING_FAULT")
                self.assertTrue(np.isfinite(c.q_cmd_sdk).all())
                self.assertFalse(c.kp_cmd_sdk.any())

    def test_hanging_only_skips_height(self):
        g = np.array([0.0, -np.sin(np.radians(50)), -np.cos(np.radians(50))])
        self.assertEqual(
            self.guard(allow_ground_checks=False, proj_grav_pelvis=g).mode,
            "DAMPING_FAULT",
        )
        self.assertEqual(
            self.guard(allow_ground_checks=False, pelvis_height_fk_m=0.1).mode, "ACTIVE"
        )

    def test_motion_switcher_must_confirm_idle(self):
        for reply, release in [
            ((1, None), 0),
            ((0, {}), 0),
            ((0, {"name": "busy"}), 1),
            ((0, {"name": "busy"}), 0),
        ]:
            m = Mock()
            m.CheckMode.return_value = reply
            m.ReleaseMode.return_value = (release, None)
            with self.assertRaises(RuntimeError):
                app.require_idle_controller(m, True)
        m.CheckMode.side_effect = [(0, {"name": "busy"}), (0, {"name": ""})]
        app.require_idle_controller(m, True)

    def test_stall_latches_even_when_control_resumes(self):
        bridge = app.UnitreeG1LowLevelBridge(dry_run=True)
        bridge.send_command(Q, Q + 40, Q + 2)
        bridge._last_cmd_refresh_sec -= 0.1
        bridge._write_lowcmd_once()
        bridge.send_command(Q, Q + 40, Q + 2)
        self.assertFalse(bridge.last_tx_kp_sdk.any())

    def test_failed_writes_are_not_counted(self):
        b = app.UnitreeG1LowLevelBridge()
        b._lowcmd_active = True
        b._sdk_pub = Mock()
        b._sdk_pub.Write.return_value = False
        b._sdk_cmd = SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(29)])
        b._crc_fn = lambda _: 0
        self.assertEqual(b.enter_damping_and_hold(0.008), 0)
        self.assertTrue(b.fault_reason)

    def test_truncated_joint_feedback(self):
        with self.assertRaises(ValueError):
            app.validate_lowstate(Q[:-1], Q, IDENTITY, G)

    def test_invalid_imu_before_normalizing(self):
        for quat in (Q[:4], Q[:4] + np.nan):
            with self.assertRaises(ValueError):
                app.validate_lowstate(Q, Q, quat, Q[:3])


class InferenceFaults(unittest.TestCase):
    def test_cuda_context_released_on_error(self):
        from scripts.sim2real.generator_numpy_runtime import TensorRT85EngineWrapper

        engine = TensorRT85EngineWrapper.__new__(TensorRT85EngineWrapper)
        engine.cuda_context = Mock()
        engine._cuda = Mock()
        engine.context = Mock()
        engine.context.execute_async_v2.return_value = False
        engine.bindings = []
        engine.stream = Mock()
        engine.output_names = []
        with self.assertRaises(RuntimeError):
            engine.run({})
        engine.cuda_context.push.assert_called_once()
        engine.cuda_context.pop.assert_called_once()


class SensorFaults(unittest.TestCase):
    def setUp(self):
        self.kin = app.G1NumpyKinematics().compute_state(Q, pelvis_quat_wxyz=IDENTITY)
        self.det = app.BoxDetectionResult(
            True,
            np.array([0.6, 0.0, self.kin.z_floor_in_g_torso + 0.14]),
            IDENTITY,
            np.eye(3)[:, :2].flatten(),
            0.95,
            120,
            "top_rect",
        )

    def test_camera_heartbeat_independent_of_box_visibility(self):
        cam = SimpleNamespace(error="", last_capture_sec=1.0)
        self.assertEqual(app.camera_fault(cam, 1.02, 0.4), "")
        self.assertEqual(app.camera_fault(cam, 1.41, 0.4), "camera_timeout")
        cam.error = "failed"
        self.assertEqual(app.camera_fault(cam, 1.02, 0.4), "failed")

    def test_no_new_camera_frames_times_out(self):
        fsm = app.BoxPoseFusionFSM()
        for i in range(22):
            out = fsm.update(
                vision_det=self.det,
                has_new_vision_frame=i == 0,
                kin=self.kin,
                contact_intent=0.0,
            )
        self.assertTrue(out.vision_lost_timeout)

    def test_initial_region_and_height(self):
        spec = app.load_onboard_yaml_config(app.DEFAULT_CONFIG_YAML)["box_spec"]
        self.assertTrue(app.valid_start_box(self.det, self.kin, spec))
        self.det.obj_pos_b[0] = 1.55
        self.assertFalse(app.valid_start_box(self.det, self.kin, spec))
        self.det.obj_pos_b[0] = 0.7
        self.det.obj_pos_b[2] -= 0.16
        self.assertFalse(app.valid_start_box(self.det, self.kin, spec))

    def test_side_rest_needs_matching_top_face_and_height(self):
        est = app.DepthBoxEstimator()
        face = np.array([[0.0, 0.0], [0.30, 0.0], [0.30, 0.28], [0.0, 0.28]])
        self.assertAlmostEqual(est.side_rest_center_z(0.34, face), 0.17)
        self.assertIsNone(est.side_rest_center_z(0.40, face))
        self.assertIsNone(est.side_rest_center_z(0.34, face * 0.6))
        self.assertIsNone(est.side_rest_center_z(0.34, face * [1.0, 0.34 / 0.28]))

    def test_side_rest_height_only_after_release(self):
        self.det.obj_pos_b[2] += 0.06
        self.det.side_rest_center_z_m = 0.17
        fsm = app.BoxPoseFusionFSM()

        def observe(contact):
            return fsm.update(
                vision_det=self.det,
                has_new_vision_frame=True,
                kin=self.kin,
                contact_intent=contact,
            ).est_obj_z_above_floor_m

        self.assertAlmostEqual(observe(0.0), 0.20)
        self.assertAlmostEqual(observe(1.0), 0.20)
        self.assertAlmostEqual(observe(0.0), 0.17)

    def test_lio_invalid_packets(self):
        for t, p, q in [
            (np.nan, Q[:3], IDENTITY),
            (1.0, Q[:3] + np.nan, IDENTITY),
            (1.0, Q[:3], Q[:4]),
        ]:
            self.assertIsNone(
                lio.unpack_lio_udp_packet(lio.pack_lio_udp_packet(t, p, q))
            )

    def test_imu_origin_conversion(self):
        np.testing.assert_allclose(
            lio.lidar_origin(Q[:3], IDENTITY, "imu"), lio.LIVOX_MID360_EXT_T_IMU
        )
        np.testing.assert_allclose(lio.lidar_origin(Q[:3], IDENTITY, "lidar"), Q[:3])

    def test_older_lio_is_ignored(self):
        packets = [
            lio.pack_lio_udp_packet(t, Q[:3], IDENTITY) for t in (20.0, 19.0, 20.0)
        ]
        sock = Mock()
        sock.recvfrom.side_effect = [(p, None) for p in packets] + [BlockingIOError()]
        self.assertIsNone(app.read_new_lio(sock, 20.0))

    def test_ros2_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = lio.emit_g1_fastlio_config_yaml(
                Path(tmp) / "test.yaml", ros_version="ros2"
            )
            params = yaml.safe_load(path.read_text(encoding="utf8"))["/**"][
                "ros__parameters"
            ]
            self.assertEqual(params["preprocess"]["blind"], 0.65)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.obs = app.RuntimeObservation(
            Q[:3],
            G,
            Q,
            Q,
            Q[:3],
            Q[:6],
            Q[:3],
            IDENTITY,
            Q[:3],
            IDENTITY,
            0.75,
            0.04,
            0.14,
            0.0,
            0.8,
        )
        self.plan = np.zeros((1, 36, 36), np.float32)
        self.plan[:, :, 29] = 0.25
        self.rt = app.PolicyRuntime(
            app.RuntimeConfig(),
            policy_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
            default_joint_pos_pol=Q,
            action_scale_pol=Q + 1,
            tracker_infer_fn=lambda _: Q,
            generator_infer_fn=lambda *_: self.plan,
        )
        self.rt.reset(self.obs)
        self.pending = []

        def submit(fn, buf, seed):
            future = Future()
            self.pending.append((self.rt.step_count, future))
            return future

        self.pool = SimpleNamespace(submit=submit)

    def test_single_submission_per_period(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        for step in range(1, 56):
            if self.pending and step - self.pending[-1][0] == 3:
                self.pending[-1][1].set_result((self.plan, 0.06))
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertEqual([s for s, _ in self.pending], [20, 40])

    def test_worker_failure_or_malformed_plan_cannot_be_installed(self):
        for value in (RuntimeError("offline"), self.plan * np.nan, self.plan[:, :1]):
            planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
            planner.request(0, {}, 0)
            f = self.pending[-1][1]
            if isinstance(value, Exception):
                f.set_exception(value)
            else:
                f.set_result((value, 0.06))
            self.assertIsNone(planner.poll(1, 36))
            self.assertTrue(planner.error)

    def test_worker_over_budget_even_if_control_clock_lags(self):
        def submit(fn, obs, seed):
            f = Future()
            f.set_result(fn(obs, seed))
            return f

        planner = app.AsyncPlanner(
            SimpleNamespace(submit=submit), self.rt.generator_infer_fn, 4
        )
        with patch("scripts.sim2real.policy_runtime.time") as clock:
            clock.monotonic.side_effect = [1.0, 1.085, 1.086]
            planner.request(0, {}, 0)
            self.assertIsNone(planner.poll(4, 36))
            self.assertEqual(planner.error, "planner_timeout")

    def test_late_result_is_discarded(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        planner.request(0, {}, 0)
        f = self.pending[-1][1]
        self.assertIsNone(planner.poll(5, 36))
        f.set_result((self.plan, 0.06))
        self.assertIsNone(planner.poll(6, 36))
        self.assertEqual(planner.error, "planner_timeout")

    def test_stuck_worker_stops_before_plan_expires(self):
        planner = app.AsyncPlanner(self.pool, self.rt.generator_infer_fn, 4)
        for step in range(40):
            self.rt.advance_after_step(self.obs, Q, planner=planner)
        self.assertTrue(self.rt.is_safe_standing)
        self.assertAlmostEqual(self.rt.current_cmd_36_pol[29], 0.0)


if __name__ == "__main__":
    unittest.main()
