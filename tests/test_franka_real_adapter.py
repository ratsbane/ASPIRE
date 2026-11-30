"""Off-robot tests for the single-arm Franka embodiment.

The fakes model what matters to the contracts: a 7-DOF arm whose forward
kinematics is a simple injective map into the workspace, a gripper whose close
is a grasp and whose open is a move, and the synthetic camera the YAM station
already uses for off-robot runs. What is under test is the adapter boundary --
the motion interlock, the workspace guard, the typed results -- not Franka
dynamics.
"""

from __future__ import annotations

import json
import time
import numpy as np
import pytest

from cap_harness.contracts import ArmCommand, Pose, RobotAction, RobotState, Trajectory
from cap_harness.errors import ErrorCode
from cap_harness.franka_real.adapter import pose_to_matrix, FrankaRealAdapter
from cap_harness.franka_real.config import FrankaStationConfig
from cap_harness.franka_real.env import ARM_DOF, RealFrankaEnv
from cap_harness.franka_real.registry import FrankaRealTaskRegistry
from cap_harness.providers.franka_kinematics import FrankaIKProvider, PANDA_LOWER, PANDA_UPPER
from cap_harness.registry import FRANKA_REAL_PUBLIC_TOOL_NAMES, ToolRegistry
from cap_harness.yam_real.cameras import SyntheticCamera

HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])


def fake_fk(q: np.ndarray) -> np.ndarray:
    """An injective toy FK: home lands mid-workspace, joints move it linearly."""
    q = np.asarray(q, dtype=np.float64)
    offset = q - HOME
    transform = np.eye(4)
    transform[:3, 3] = [
        0.45 + 0.1 * float(offset[0]),
        0.0 + 0.1 * float(offset[1]),
        0.30 + 0.1 * float(offset[3]),
    ]
    return transform


class FakeState:
    def __init__(self, q, fz=0.0):
        self.q = list(q)
        self.dq = [0.0] * ARM_DOF
        self.O_F_ext_hat_K = [0.0, 0.0, fz, 0.0, 0.0, 0.0]


class FakeClock:
    """A monotonic clock the fake control context advances by one tick per ok()."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeContext:
    """A panda_py control context that ticks a fixed number of times, instantly
    in wall time while advancing the fake clock by the control period."""

    def __init__(self, ticks, clock=None):
        self.ticks = ticks
        self.clock = clock

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ok(self):
        self.ticks -= 1
        if self.clock is not None:
            self.clock.t += 0.01
        return self.ticks >= 0


class FakeImpedanceController:
    def __init__(self, panda):
        self.panda = panda
        self.commands = []

    def set_impedance(self, matrix):
        self.stiffness_z = float(np.asarray(matrix)[2, 2])

    def set_nullspace_stiffness(self, value):
        pass

    def set_control(self, position, orientation, q_nullspace):
        self.commands.append(np.asarray(position, dtype=np.float64))
        self.panda.commanded = np.asarray(position, dtype=np.float64)


class FakePanda:
    """Joint batches land exactly; under impedance control the hand follows the
    command until an optional surface stops it, pushing back at 300 N/m."""

    def __init__(self, clock=None):
        self.clock = clock if clock is not None else FakeClock()
        self.q = np.array(HOME)
        self.batches = []
        self.surface_z = None
        self.commanded = None
        self.controller = None
        #: Fraction of the command's descent the hand actually follows; 1.0 is
        #: a hand that tracks, less is the live arm's friction-bound trailing.
        self.follow = 1.0
        self.start_z = None
        #: panda_py's state log: fed per read here, as the real one is when idle.
        self.log_enabled = False
        self.log_rows: list = []

    def enable_logging(self, buffer_size):
        self.log_enabled = True
        self.log_rows = []

    def disable_logging(self):
        self.log_enabled = False

    def get_log(self):
        keys = ("q", "dq", "tau_J", "tau_ext_hat_filtered", "O_T_EE", "O_F_ext_hat_K", "time")
        return {key: [row[key] for row in self.log_rows] for key in keys}

    def _log_sample(self, state):
        if not self.log_enabled:
            return
        self.log_rows.append(
            {
                "q": np.asarray(state.q, dtype=np.float64),
                "dq": np.zeros(7),
                "tau_J": np.zeros(7),
                "tau_ext_hat_filtered": np.zeros(7),
                "O_T_EE": fake_fk(self.q).T.reshape(16),
                "O_F_ext_hat_K": np.asarray(state.O_F_ext_hat_K, dtype=np.float64),
                "time": np.asarray([float(len(self.log_rows))]),
            }
        )

    def get_state(self):
        state = self._get_state()
        self._log_sample(state)
        return state

    def _get_state(self):
        fz = 0.0
        if (
            self.commanded is not None
            and self.surface_z is not None
            and self.commanded[2] < self.surface_z
        ):
            fz = 300.0 * (self.surface_z - self.commanded[2])
        return FakeState(self.q, fz)

    def get_position(self):
        here = fake_fk(self.q)[:3, 3].copy()
        if self.commanded is not None:
            here = self.commanded.copy()
            if self.follow < 1.0:
                if self.start_z is None:
                    self.start_z = float(fake_fk(self.q)[2, 3])
                here[2] = self.start_z - self.follow * (self.start_z - here[2])
            if self.surface_z is not None:
                here[2] = max(here[2], self.surface_z)
        return here

    def get_orientation(self):
        return np.array([0.0, 1.0, 0.0, 0.0])

    def start_controller(self, controller):
        self.controller = controller

    def stop_controller(self):
        self.controller = None

    def create_context(self, frequency, max_runtime):
        return FakeContext(int(frequency * max_runtime), self.clock)

    def move_to_joint_position(self, waypoints, speed_factor=0.1):
        self.batches.append((np.asarray(waypoints, dtype=np.float64), speed_factor))
        self.q = np.asarray(waypoints, dtype=np.float64).reshape(-1, ARM_DOF)[-1]
        return True


class FakeGripperState:
    def __init__(self, width):
        self.width = width


class FakeGripper:
    def __init__(self):
        self.width = 0.08
        self.grasps = []

    def read_once(self):
        return FakeGripperState(self.width)

    def move(self, width, speed):
        self.width = float(width)
        return True

    def grasp(self, width, speed, force, epsilon_inner, epsilon_outer):
        self.grasps.append({"width": width, "force": force})
        self.width = max(float(width), 0.028)  # a block stops the fingers
        return True


def build(allow_motion: bool = True, camera=None):
    panda = FakePanda()
    env = RealFrankaEnv(
        FrankaStationConfig(),
        panda=panda,
        gripper=FakeGripper(),
        camera=camera if camera is not None else SyntheticCamera(),
        fk=fake_fk,
        impedance_controller=lambda: FakeImpedanceController(panda),
        clock=panda.clock,
    )
    adapter = FrankaRealAdapter(env, allow_physical_motion=allow_motion)
    adapter.reset("stack_blocks", 0)
    return env, adapter


def home_trajectory(adapter, target):
    state = adapter.get_robot_state()
    return Trajectory(
        joint_positions=np.asarray(target, dtype=np.float64).reshape(-1, ARM_DOF),
        dt_s=0.05,
        joint_names=state.joint_names["primary"],
        planner="joint_interpolation",
        collision_aware=False,
        expected_start=state,
        embodiment="franka_real",
    )


def test_observation_refuses_a_stale_wrist_frame(monkeypatch):
    """Run 0242: the USB stream stalled 23 s before the final verify, the
    camera thread kept handing out its last frame, and the verify called a
    block lost that stood exactly where the hand had put it."""
    from cap_harness.franka_real import adapter as adapter_module
    from cap_harness.yam_real.cameras import CameraFrame

    class StaleCamera(SyntheticCamera):
        """Live for the reset's first look, then the stream stalls."""

        stalled = False

        def read(self):
            frame = super().read()
            if not self.stalled:
                return frame
            return CameraFrame(
                rgb=frame.rgb,
                depth_m=frame.depth_m,
                intrinsics=frame.intrinsics,
                timestamp_s=time.monotonic() - 30.0,
            )

    monkeypatch.setattr(adapter_module, "CAMERA_WAIT_S", 0.1)
    camera = StaleCamera()
    _, adapter = build(camera=camera)
    assert adapter.get_observation().cameras["wrist"] is not None
    camera.stalled = True
    with pytest.raises(ValueError, match="stalled"):
        adapter.get_observation()
    _, live = build()
    assert live.get_observation().cameras["wrist"] is not None


def test_observation_carries_a_posed_wrist_camera():
    _, adapter = build()
    observation = adapter.get_observation()
    assert set(observation.cameras) == {"wrist"}
    camera = observation.cameras["wrist"]
    # The camera's own optical frame is named; its pose maps it to base. Both
    # set to "base" would silently skip point-cloud transforms (found live).
    assert camera.frame == "wrist_camera"
    assert camera.camera_pose.frame == "base"
    # The camera rides the hand: its pose must sit near the FK answer for the hand.
    hand = adapter.get_robot_state().end_effector_poses["primary"].position
    assert np.linalg.norm(camera.camera_pose.position - hand) < 0.15
    assert observation.robot_state.embodiment == "franka_real"


def test_unauthorized_motion_is_a_typed_interlock_not_an_exception():
    env, adapter = build(allow_motion=False)
    result = adapter.execute_trajectory(home_trajectory(adapter, HOME))
    assert result.ok is False
    assert result.error.code is ErrorCode.SAFETY_INTERLOCK
    assert env._panda.batches == []
    gripper = adapter.set_gripper(0.0)
    assert gripper.ok is False and gripper.error.code is ErrorCode.SAFETY_INTERLOCK
    assert adapter.get_observation() is not None  # observing stays allowed


def test_workspace_guard_refuses_an_out_of_box_waypoint():
    env, adapter = build()
    runaway = HOME.copy()
    runaway[1] += 4.0  # beyond the joint limit AND far outside the box
    result = adapter.execute_trajectory(home_trajectory(adapter, runaway))
    assert result.ok is False
    assert result.error.code is ErrorCode.SAFETY_INTERLOCK
    assert env._panda.batches == []


def test_only_the_table_floor_bounds_a_waypoint():
    """Doug (2026-11-26): the arm's own limits are the safety bound. A
    waypoint in clear air outside the table region runs; one below the
    table floor is still refused."""
    import dataclasses

    from cap_harness.franka_real.config import FrankaWorkspace

    env, adapter = build()
    over_the_base = HOME.copy()
    over_the_base[0] -= 2.5  # x 0.20, nearer the base than the table region's 0.25
    assert not env.config.workspace.contains(fake_fk(over_the_base)[:3, 3])
    assert adapter.execute_trajectory(home_trajectory(adapter, over_the_base)).ok is True

    env, adapter = build()
    env.config = dataclasses.replace(env.config, workspace=FrankaWorkspace(z=(0.25, 0.70)))
    below = HOME.copy()
    below[3] -= 0.6  # z 0.24, under this floor
    result = adapter.execute_trajectory(home_trajectory(adapter, below))
    assert result.ok is False and result.error.code is ErrorCode.SAFETY_INTERLOCK
    assert "below the table floor" in result.error.message
    assert env._panda.batches == []


def test_a_trajectory_executes_through_the_single_chokepoint():
    env, adapter = build()
    target = HOME.copy()
    target[0] += 0.2
    result = adapter.execute_trajectory(home_trajectory(adapter, target))
    assert result.ok is True and result.steps_executed == 1
    assert env.motions_executed == 1
    assert np.allclose(env._panda.q, target)
    assert result.diagnostics["retimed_by"] == "panda_py_motion_generator"


def test_a_straight_dense_path_decimates_to_its_endpoints():
    """The generator rests at every waypoint it is given (a 19-waypoint
    descent took ~2 minutes live), so colinear interior waypoints add stops
    and no information."""
    env, adapter = build()
    target = HOME.copy()
    target[3] += 0.5
    dense = np.linspace(HOME, target, 19)
    result = adapter.execute_trajectory(home_trajectory(adapter, dense))
    assert result.ok is True
    sent, _ = env._panda.batches[-1]
    assert sent.shape[0] == 2
    assert np.allclose(sent[0], HOME) and np.allclose(sent[-1], target)


def test_decimation_keeps_corners_and_stays_true_to_the_plan():
    env, adapter = build()
    mid = HOME.copy()
    mid[1] += 0.4
    end = HOME.copy()
    end[1] += 0.4
    end[3] += 0.4
    dense = np.vstack([np.linspace(HOME, mid, 10), np.linspace(mid, end, 10)[1:]])
    result = adapter.execute_trajectory(home_trajectory(adapter, dense))
    assert result.ok is True
    sent, _ = env._panda.batches[-1]
    assert 3 <= sent.shape[0] <= 4  # the corner survives, the straights do not
    # Fidelity: every planned waypoint lies within tolerance of the sent path.
    tolerance = env.config.waypoint_chord_tolerance_rad
    for q in dense:
        best = min(
            _point_to_segment(q, sent[i], sent[i + 1])
            for i in range(sent.shape[0] - 1)
        )
        assert best <= tolerance + 1e-9


def _point_to_segment(point, start, end):
    chord = end - start
    length_sq = float(chord @ chord)
    if length_sq < 1e-12:
        return float(np.linalg.norm(point - start))
    t = float(np.clip((point - start) @ chord / length_sq, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + t * chord)))


def test_an_unprovable_chord_falls_back_to_the_dense_path():
    """Decimation re-guards the chords it executes in place of the planned
    waypoints; when that cannot be shown safe, slow and dense wins."""
    env, adapter = build()
    mid = HOME.copy()
    mid[1] += 0.4
    end = HOME.copy()
    end[1] += 0.4
    end[3] += 0.4
    dense = np.vstack([np.linspace(HOME, mid, 10), np.linspace(mid, end, 10)[1:]])
    planned = {tuple(np.round(q, 9)) for q in dense}
    real_guard = env.guard_waypoints

    def refuse_synthetic_samples(points):
        for q in np.asarray(points, dtype=np.float64).reshape(-1, ARM_DOF):
            if tuple(np.round(q, 9)) not in planned:
                return "synthetic chord sample refused"
        return real_guard(points)

    env.guard_waypoints = refuse_synthetic_samples
    result = adapter.execute_trajectory(home_trajectory(adapter, dense))
    assert result.ok is True
    sent, _ = env._panda.batches[-1]
    assert sent.shape[0] == dense.shape[0]


def test_step_moves_one_waypoint_and_the_gripper():
    env, adapter = build()
    target = HOME.copy()
    target[3] += 0.1
    action = RobotAction(
        arms={
            "primary": ArmCommand(
                mode="joint_position",
                target=target,
                gripper_position=0.3,
                embodiment="franka_real",
            )
        }
    )
    result = adapter.step(action)
    assert result.ok is True
    assert env._gripper.grasps, "closing from open must be a force grasp, not a move"


def test_closing_on_a_block_still_reports_success():
    """The fingers stop at the block, not the commanded width; that is a grasp."""
    env, adapter = build()
    result = adapter.set_gripper(0.1)
    assert result.ok is True
    assert env._gripper.width == pytest.approx(0.028)


def test_recommanding_the_held_width_is_a_noop():
    """Planned trajectories carry per-waypoint gripper values, and after a
    carry the final value re-commands the width the fingers already hold.
    Live, libfranka failed that command while gripping ('libfranka gripper:
    Command failed!') and poisoned an otherwise successful motion."""
    env, _ = build()
    env._gripper.width = 0.028  # holding a block
    result = env.set_gripper_width(0.0285)
    assert result["ok"] is True
    assert result["noop"] == "already at width"
    assert env._gripper.grasps == []
    assert env._gripper.width == pytest.approx(0.028)


def test_reclosing_while_holding_never_reaches_libfranka():
    """The live re-stack's failed moves: the trajectory re-asserts the
    program's close command (0.02 m) while the fingers hold a block at
    0.028 m, and libfranka rejects a fresh grasp mid-grip. Re-closing while
    holding must be a successful no-op; opening clears the hold."""
    env, adapter = build()
    adapter.set_gripper(0.25)  # the fake block stops the fingers at 0.028
    assert len(env._gripper.grasps) == 1
    result = env.set_gripper_width(0.02)
    assert result["ok"] is True
    assert result["noop"] == "already grasping"
    assert len(env._gripper.grasps) == 1  # no second grasp command was sent
    env.set_gripper_width(0.08)  # open releases the hold
    result = env.set_gripper_width(0.02)  # a fresh close grasps again
    assert "noop" not in result
    assert len(env._gripper.grasps) == 2


def test_go_home_opens_and_returns_to_the_profile_home():
    env, adapter = build()
    env._panda.q = HOME + 0.1
    result = adapter.go_home()
    assert result.ok is True
    assert np.allclose(env._panda.q, HOME)
    assert env._gripper.width == pytest.approx(0.08)


def test_the_registry_resolves_only_supported_tasks():
    registry = FrankaRealTaskRegistry()
    metadata = registry.resolve("stack_blocks", 0)
    assert metadata.scene_reset == "skill"
    with pytest.raises(ValueError):
        registry.resolve("fold_laundry", 0)


def test_extension_tools_register_under_the_approved_prefix():
    from cap_harness.api import CapApi

    _, adapter = build()
    api = CapApi(adapter, default_camera="wrist")
    registry = api.register_tools(
        ToolRegistry(public_extension_allowlist=FRANKA_REAL_PUBLIC_TOOL_NAMES)
    )
    names = {spec.name for spec in registry.all_specs(public_only=True)}
    assert "franka_real.get_task_metadata" in names
    assert "franka_real.get_controller_metadata" in names
    assert "franka_real.descend_to_contact" in names
    assert "franka_real.report_hand_eye_residual" in names
    assert "franka_real.policy_chunk" in names
    assert "franka_real.announce" in names
    assert "move_to_pose" in names


def test_status_page_is_off_unless_asked_for(monkeypatch):
    """Without CAP_HARNESS_STATUS_DIR nothing is published and announce is a no-op."""
    from cap_harness.franka_real.status import STATUS_DIR_ENV

    monkeypatch.delenv(STATUS_DIR_ENV, raising=False)
    _, adapter = build()
    assert getattr(adapter, "_status", None) is None
    assert adapter.announce("leg 1/6: looking for the red block") == {"ok": True}
    adapter.close()


def test_status_page_mirrors_announcements_frames_and_plant_events(monkeypatch, tmp_path):
    """The status publisher writes status.json and a camera thumbnail from the
    station's latest frame, takes the program's announcement and the env's
    last command event, and marks the run ended at close."""
    from cap_harness.franka_real.status import STATUS_DIR_ENV

    monkeypatch.setenv(STATUS_DIR_ENV, str(tmp_path))
    env, adapter = build()
    publisher = adapter._status
    assert publisher is not None
    adapter.announce("leg 2/6: carrying the red block to (52, -7)")
    env.note_event("descend", floor_z=0.02, speed_m_s=0.02, start_z=0.1)
    publisher._publish()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["activity"] == "leg 2/6: carrying the red block to (52, -7)"
    assert status["plant"] == "descending until contact"
    assert status["driver"] == "program"
    assert status["running"] is True
    assert (tmp_path / "wrist.jpg").read_bytes()[:2] == b"\xff\xd8"
    adapter.close()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["running"] is False
    assert "ended_t" in status


def test_status_publisher_swallows_its_own_failures(tmp_path):
    """A camera that raises costs the publisher a counted error, never the run."""
    from cap_harness.franka_real.status import StatusPublisher

    class Broken:
        events = []

        def capture(self):
            raise RuntimeError("no frame")

    publisher = StatusPublisher(Broken(), tmp_path)
    publisher._publish()
    assert publisher.errors == 1
    assert json.loads((tmp_path / "status.json").read_text())["cameras"] == []


def test_contact_descent_stops_on_a_surface_and_unloads():
    env, adapter = build()
    env._panda.surface_z = 0.26  # a block top 4 cm under the hand at home
    result = adapter.descend_to_contact(floor_z=0.25)
    assert result.ok, result.error
    report = result.diagnostics
    assert report["contact"] is True
    assert report["stop"] == "contact"
    assert abs(report["contact_z"] - 0.26) < 0.003
    assert abs(report["travel_m"] - 0.04) < 0.003
    # The controller is released, the motion is counted, and the unload eased
    # the command back up to the surface so a release does not spring the hand on.
    assert env._panda.controller is None
    assert env.motions_executed == 1
    assert abs(float(env._panda.commanded[2]) - 0.26) < 0.002


def test_contact_descent_reaches_the_floor_in_free_air():
    env, adapter = build()
    result = adapter.descend_to_contact(floor_z=0.25)
    assert result.ok, result.error
    report = result.diagnostics
    assert report["contact"] is False
    assert report["stop"] == "floor"
    assert abs(report["travel_m"] - 0.05) < 0.003
    assert report["series_columns"] == ["t_s", "command_z", "hand_z", "fz_n"]
    assert len(report["series"]) > 10


def test_contact_descent_stops_pressing_when_the_hand_will_not_follow():
    # Live, the hand trailed a 20 mm/s command at about half speed and by 21 mm
    # at a floor 42 mm down; the floor bounds the hand, and the command may lead
    # it by at most the press budget before the descent gives up as a press.
    env, adapter = build()
    env._panda.follow = 0.3
    result = adapter.descend_to_contact(floor_z=0.25)
    assert result.ok, result.error
    report = result.diagnostics
    assert report["contact"] is False
    assert report["stop"] == "press"
    assert report["travel_m"] < 0.05
    assert float(env._panda.commanded[2]) < 0.25  # the command went below the floor
    assert report["lag_m"] > 0.03


def test_episode_recorder_writes_arm_log_cameras_and_events(tmp_path):
    import json
    import time

    class Observer:
        root = tmp_path
        capture_videos = True

    panda = FakePanda()
    env = RealFrankaEnv(
        FrankaStationConfig(),
        panda=panda,
        gripper=FakeGripper(),
        camera=SyntheticCamera(),
        fk=fake_fk,
        impedance_controller=lambda: FakeImpedanceController(panda),
        clock=panda.clock,
    )
    adapter = FrankaRealAdapter(env, allow_physical_motion=True, run_observer=Observer())
    adapter.reset("stack_blocks", 0)  # starts the recorder
    adapter.set_gripper(0.5)
    panda.surface_z = 0.26
    assert adapter.descend_to_contact(floor_z=0.25).ok
    time.sleep(0.3)  # a few camera samples at 20 Hz
    adapter.finish_episode_recording()
    adapter.finish_episode_recording()  # idempotent

    raw = tmp_path / "episode" / "raw"
    meta = json.loads((raw / "metadata.json").read_text())
    assert meta["arm_samples"] > 0
    assert meta["camera_samples"] >= 2
    assert meta["sample_errors"] == 0
    assert np.load(raw / "arm-q.npy").shape == (meta["arm_samples"], 7)
    assert np.load(raw / "arm-O_T_EE.npy").shape == (meta["arm_samples"], 16)
    assert np.load(raw / "arm-time_ms.npy").shape == (meta["arm_samples"],)
    assert np.load(raw / "gripper-width_m.npy").shape == (meta["camera_samples"],)
    kinds = [event["kind"] for event in json.loads((raw / "events.json").read_text())]
    assert "gripper" in kinds and "descend" in kinds and "descend_done" in kinds
    role = env.config.camera.role
    assert (tmp_path / "media" / "videos" / f"{role}-images-rgb.mp4").exists()
    assert np.load(raw / f"camera-{role}-fresh.npy").dtype == bool
    assert meta["clock_pairs"][0]["label"] == "start"


def test_reported_residuals_teach_the_eye_and_persist(tmp_path):
    from cap_harness.franka_real.config import FrankaCameraConfig

    correction = tmp_path / "wrist-correction.json"
    config = FrankaStationConfig(camera=FrankaCameraConfig(correction_file=str(correction)))

    def make():
        panda = FakePanda()
        env = RealFrankaEnv(
            config,
            panda=panda,
            gripper=FakeGripper(),
            camera=SyntheticCamera(),
            fk=fake_fk,
            impedance_controller=lambda: FakeImpedanceController(panda),
            clock=panda.clock,
        )
        adapter = FrankaRealAdapter(env, allow_physical_motion=True)
        adapter.reset("stack_blocks", 0)
        return adapter

    adapter = make()
    before = adapter.get_observation().cameras["wrist"].camera_pose.position.copy()
    rotation = pose_to_matrix(adapter.get_robot_state().end_effector_poses["primary"])[:3, :3]
    # The camera saw the block 3 cm further in +y than the hand placed it.
    report = adapter.report_hand_eye_residual([0.50, 0.03], [0.50, 0.00])
    assert report["alpha"] == 1.0  # the first sample is taken whole
    assert report["drift"] is True
    assert np.allclose(report["offset_xyz"], [0.0, -0.03, 0.0], atol=1e-4)
    # Kept in the hand frame, where a shifted mount puts the error, so the
    # lesson turns with the wrist.
    assert np.allclose(report["offset_hand_xyz"], rotation.T @ [0.0, -0.03, 0.0], atol=1e-4)
    after = adapter.get_observation().cameras["wrist"].camera_pose.position
    assert np.allclose(after - before, [0.0, -0.03, 0.0], atol=1e-4)
    # Later residuals are averaged in, touch included (probing shoves blocks).
    report = adapter.report_hand_eye_residual([0.40, -0.01], [0.40, 0.00])
    assert report["alpha"] == 0.15 and report["drift"] is False
    assert abs(report["offset_xyz"][1] - (-0.0285)) < 1e-4
    report = adapter.report_hand_eye_residual([0.40, 0.00], [0.40, 0.00], source="touch")
    assert report["alpha"] == 0.15
    report = adapter.report_hand_eye_residual([0.40, 0.00], [0.40, 0.00], weight=1.0)
    assert report["alpha"] == 1.0
    assert adapter.get_controller_metadata()["wrist_correction_samples"] == 4
    # The correction outlives the adapter.
    assert correction.is_file()
    fresh = make()
    assert np.allclose(fresh.wrist_correction_xyz_at(rotation), [0.0, -0.0285, 0.0], atol=1e-4)
    with pytest.raises(ValueError):
        adapter.report_hand_eye_residual([0.4], [0.4, 0.0])
    # A file from the base-frame days is read as a yaw-zero, hand-down lesson.
    correction.write_text(json.dumps({"offset_xyz": [0.01, 0.02, 0.0], "samples": 3, "history": []}))
    old = make()
    assert np.allclose(old.wrist_correction_hand_xyz, [0.01, -0.02, 0.0])


def _tilted_camera_config(tilt_deg: float) -> FrankaStationConfig:
    """A station whose wrist camera is mounted ``tilt_deg`` off about its x axis."""
    from cap_harness.franka_real.config import FrankaCameraConfig
    from cap_harness.geometry import matrix_to_quaternion_wxyz, quaternion_wxyz_to_matrix

    def about_x(degrees):
        angle = np.deg2rad(degrees)
        return np.array(
            [[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]]
        )

    # The fake hand at home points its z up, where the real one points down;
    # flip the mount so the synthetic plane lies below the camera like a table.
    nominal = quaternion_wxyz_to_matrix(FrankaCameraConfig().hand_eye_quaternion_wxyz)
    quaternion = tuple(
        float(v) for v in matrix_to_quaternion_wxyz(nominal @ about_x(180.0) @ about_x(tilt_deg))
    )
    return FrankaStationConfig(camera=FrankaCameraConfig(hand_eye_quaternion_wxyz=quaternion))


def test_the_eye_levels_itself_against_the_table():
    # The synthetic camera sees a plane perpendicular to its optical axis. With
    # the camera mounted 12 degrees off, that plane reads as a 12-degree slope
    # unless the adapter levels it; afterwards it is horizontal at table height.
    for tilt in (0.0, 12.0):
        panda = FakePanda()
        env = RealFrankaEnv(
            _tilted_camera_config(tilt),
            panda=panda,
            gripper=FakeGripper(),
            camera=SyntheticCamera(),
            fk=fake_fk,
            impedance_controller=lambda: FakeImpedanceController(panda),
            clock=panda.clock,
        )
        adapter = FrankaRealAdapter(env, allow_physical_motion=False)
        adapter.reset("stack_blocks", 0)
        observation = adapter.get_observation()
        report = adapter.last_level_report
        assert report["leveled"] is True, report
        assert abs(report["tilt_deg"] - tilt) < 0.5, report
        # The levelled optical axis points straight down.
        from cap_harness.geometry import pose_to_matrix

        camera = pose_to_matrix(observation.cameras["wrist"].camera_pose)
        optical_axis = camera[:3, :3] @ np.array([0.0, 0.0, 1.0])
        assert optical_axis[2] < -0.9999, optical_axis
        # And the synthetic plane, 0.75 m down the axis, sits at the table height.
        plane_z = camera[2, 3] + 0.75 * optical_axis[2]
        assert abs(plane_z - env.config.table_plane_z) < 0.002, plane_z
        assert adapter.get_controller_metadata()["wrist_level"]["leveled"] is True


def test_contact_descent_is_guarded_like_a_waypoint():
    env, adapter = build()
    below_box = adapter.descend_to_contact(floor_z=0.0)
    assert not below_box.ok
    assert below_box.error.code == ErrorCode.SAFETY_INTERLOCK
    too_close = adapter.descend_to_contact(floor_z=0.29)
    assert not too_close.ok
    assert "start the descent higher" in too_close.error.message
    assert env.motions_executed == 0

    _, locked = build(allow_motion=False)
    denied = locked.descend_to_contact(floor_z=0.25)
    assert not denied.ok
    assert denied.error.code == ErrorCode.SAFETY_INTERLOCK


def test_ik_provider_round_trips_through_the_same_fk():
    def toy_ik(matrix, q_init=None, q_7=None):
        """Invert fake_fk for the three coupled joints."""
        q = HOME.copy()
        q[0] = (matrix[0, 3] - 0.45) / 0.1 + HOME[0]
        q[1] = (matrix[1, 3] - 0.0) / 0.1 + HOME[1]
        q[3] = (matrix[2, 3] - 0.30) / 0.1 + HOME[3]
        return q

    provider = FrankaIKProvider(ik=toy_ik, fk=fake_fk)
    _, adapter = build()
    state = adapter.get_robot_state()
    # The toy FK has identity rotation, so the target must too.
    target = Pose(
        position=np.array([0.5, 0.05, 0.25]),
        quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        frame="base",
    )
    result = provider.solve_ik(target, state)
    assert result.ok is True
    assert np.allclose(fake_fk(result.joint_positions)[:3, 3], target.position)

    unreachable = Pose(
        position=np.array([0.5, 20.0, 0.25]),
        quaternion_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        frame="base",
    )
    refused = provider.solve_ik(unreachable, state)
    assert refused.ok is False
    assert refused.error.code in (ErrorCode.IK_UNREACHABLE, ErrorCode.IK_FAILED)


def test_real_solver_reseeds_from_home_when_the_arm_has_wound_into_another_branch():
    """Regression for run 0229: after five round trips the arm sat at
    q = (-1.835, -1.457, 1.82, -2.147, 1.591, 1.837, -0.038), shoulder turned
    105 degrees with the forearm turned back, and the retreat straight up from
    the place -- a pose reached on every earlier leg -- was 'unreachable'
    because the analytical solver stays in its seed's branch."""
    panda_py = pytest.importorskip("panda_py")

    provider = FrankaIKProvider(ik=panda_py.ik, fk=panda_py.fk)
    wound = np.array([-1.835, -1.457, 1.82, -2.147, 1.591, 1.837, -0.038])
    state = RobotState(
        joint_positions={"primary": wound},
        joint_velocities={"primary": np.zeros(ARM_DOF)},
        end_effector_poses={
            "primary": Pose(
                position=np.asarray(panda_py.fk(wound))[:3, 3],
                quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
                frame="base",
            )
        },
        gripper_positions={"primary": 1.0},
        base_frame="base",
        embodiment="franka_real",
    )
    retreat = Pose(
        position=np.array([0.53, 0.0, 0.14]),
        quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
        frame="base",
    )
    result = provider.solve_ik(retreat, state)
    assert result.ok is True, result.error
    assert np.allclose(np.asarray(panda_py.fk(result.joint_positions))[:3, 3], retreat.position, atol=0.005)
    assert np.all(result.joint_positions >= PANDA_LOWER) and np.all(result.joint_positions <= PANDA_UPPER)
    # Either seed may find it: the numeric polish from the measured seed now
    # reaches the retreat without the home reseed.
    assert result.diagnostics["seeded_from"] in ("measured", "home")


def test_real_solver_lifts_from_a_place_near_a_branch_boundary():
    """Regression for runs 1419 and 1443 (2026-11-26): at a place the arm sat
    where the seed's branch exists only at the seed's own q_7, so ik() gave NaN
    at every q_7 on the sweep's grid, the home seed found the far branch, and
    the straight lift planned a swing to z 0.71 that the guard refused. With
    every branch considered, the lift is a short move."""
    panda_py = pytest.importorskip("panda_py")

    provider = FrankaIKProvider()
    at_place = np.array([-2.29, -1.506, 1.803, -1.98, 1.587, 1.818, 0.96])
    here = np.asarray(panda_py.fk(at_place))
    state = RobotState(
        joint_positions={"primary": at_place},
        joint_velocities={"primary": np.zeros(ARM_DOF)},
        end_effector_poses={
            "primary": Pose(position=here[:3, 3], quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]), frame="base")
        },
        gripper_positions={"primary": 1.0},
        base_frame="base",
        embodiment="franka_real",
    )
    lift = here.copy()
    lift[2, 3] = 0.14
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(lift[:3, :3]).as_quat()
    target = Pose(position=lift[:3, 3], quaternion_wxyz=np.array([w, x, y, z]), frame="base")
    result = provider.solve_ik(target, state)
    assert result.ok is True, result.error
    assert result.diagnostics["seeded_from"] == "measured"
    assert result.diagnostics["seed_distance_rad"] < 1.0
    assert np.allclose(np.asarray(panda_py.fk(result.joint_positions))[:3, 3], lift[:3, 3], atol=0.005)


def test_real_solver_keeps_the_base_unwound_at_the_shoulder_singularity():
    """Regression for runs 1866-1899 (2026-11-27): a square hover at
    (0.556, 0.03, 0.33) has its natural solution at joint 2 = 0, where the
    closed form misses by 13 mm; every other wrist angle gave the base at
    +-1.3-2.2 rad, the arm wound toward the base's stop over the legs, and
    moves stopped short. From an unwound seed the answer stays unwound."""
    panda_py = pytest.importorskip("panda_py")

    provider = FrankaIKProvider()
    seed = np.array([0.27, 0.31, -0.21, -2.2, 0.11, 2.5, 2.05])
    here = np.asarray(panda_py.fk(seed))
    hover = np.asarray(panda_py.fk(np.array([1.39, 0.11, -1.37, -2.03, 0.12, 2.05, 0.75])))
    state = RobotState(
        joint_positions={"primary": seed},
        joint_velocities={"primary": np.zeros(ARM_DOF)},
        end_effector_poses={
            "primary": Pose(position=here[:3, 3], quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]), frame="base")
        },
        gripper_positions={"primary": 1.0},
        base_frame="base",
        embodiment="franka_real",
    )
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(hover[:3, :3]).as_quat()
    target = Pose(position=hover[:3, 3], quaternion_wxyz=np.array([w, x, y, z]), frame="base")
    result = provider.solve_ik(target, state)
    assert result.ok is True, result.error
    assert abs(float(result.joint_positions[0])) < 0.6
    assert result.diagnostics["seed_distance_rad"] < 2.0
    assert np.allclose(np.asarray(panda_py.fk(result.joint_positions))[:3, 3], hover[:3, 3], atol=0.005)


def test_real_solver_reaches_a_yawed_down_grasp():
    """Regression for the first live stack attempt: a down-grasp at -48 deg
    yaw was 'unreachable' while q_7 stayed pinned at the seed's value."""
    panda_py = pytest.importorskip("panda_py")
    import math

    provider = FrankaIKProvider(ik=panda_py.ik, fk=panda_py.fk)
    state = RobotState(
        joint_positions={"primary": HOME},
        joint_velocities={"primary": np.zeros(ARM_DOF)},
        end_effector_poses={
            "primary": Pose(
                position=np.asarray(panda_py.fk(HOME))[:3, 3],
                quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
                frame="base",
            )
        },
        gripper_positions={"primary": 1.0},
        base_frame="base",
        embodiment="franka_real",
    )
    yaw = math.radians(-48.0)
    target = Pose(
        position=np.array([0.437, 0.002, 0.107]),
        quaternion_wxyz=np.array(
            [0.0, math.cos(yaw / 2.0), math.sin(yaw / 2.0), 0.0]
        ),
        frame="base",
    )
    result = provider.solve_ik(target, state)
    assert result.ok is True, result.error and result.error.message
    reached = np.asarray(panda_py.fk(result.joint_positions))
    assert np.linalg.norm(reached[:3, 3] - target.position) < 0.005
    # The achieved orientation matches the yawed grasp, not just the position.
    alignment = float(np.trace(reached[:3, :3].T @ target.as_matrix()[:3, :3]))
    assert alignment > 1.0 + 2.0 * np.cos(np.deg2rad(3.0))


def test_colorblob_provider_segments_a_blue_region():
    from cap_harness.providers.colorblob import ColorBlobSegmentationProvider
    from cap_harness.contracts import CameraObservation, Pose

    rgb = np.full((60, 80, 3), 120, dtype=np.uint8)
    rgb[20:40, 30:60] = (40, 50, 200)   # a blue patch, 600 px
    camera = CameraObservation(
        rgb=rgb,
        depth_m=np.full((60, 80), 0.5),
        intrinsics=np.array([[100.0, 0, 40], [0, 100.0, 30], [0, 0, 1]]),
        frame="base",
        camera_pose=Pose(
            position=np.zeros(3),
            quaternion_wxyz=np.array([1.0, 0, 0, 0]),
            frame="base",
        ),
    )
    provider = ColorBlobSegmentationProvider()
    found = provider.segment_text(camera, "blue block")
    assert found.ok is True
    mask = found.segmentations[0].mask
    assert mask[30, 45] and not mask[5, 5]
    assert found.segmentations[0].score <= 0.8  # a heuristic never claims certainty

    missing = provider.segment_text(camera, "red block")
    assert missing.ok is False

    unknown = provider.segment_text(camera, "the mug")
    assert unknown.ok is False


def test_scene_pose_solver_recovers_a_known_camera():
    """Synthetic truth: place a camera, generate its view of the plane and two
    landmarks, and demand the solver hand the pose back."""
    from cap_harness.franka_real.scene_calibration import solve_pose

    angle = np.deg2rad(32.0)
    yaw_true = np.deg2rad(14.0)
    pitch = np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle), np.cos(angle)],
    ])
    spin = np.array([
        [np.cos(yaw_true), -np.sin(yaw_true), 0],
        [np.sin(yaw_true), np.cos(yaw_true), 0],
        [0, 0, 1],
    ])
    rotation_true = spin @ pitch
    position_true = np.array([0.52, 0.31, 0.47])

    world_landmarks = {
        "blue": np.array([0.461, -0.156, 0.075]),
        "red": np.array([0.394, -0.062, 0.072]),
    }
    inverse = rotation_true.T
    landmarks = {
        name: (inverse @ (w - position_true), w) for name, w in world_landmarks.items()
    }
    table_z = 0.0177
    # The table plane, seen from the camera: world normal +z, height table_z.
    normal_cam = inverse @ np.array([0.0, 0.0, 1.0])
    point_on_plane_cam = inverse @ (np.array([0.45, 0.0, table_z]) - position_true)
    offset = -float(normal_cam @ point_on_plane_cam)

    transform, report = solve_pose((normal_cam, offset), landmarks, table_z)
    assert np.allclose(transform[:3, 3], position_true, atol=1e-6)
    assert np.allclose(transform[:3, :3], rotation_true, atol=1e-6)
    assert all(v < 0.01 for v in report["per_landmark_residual_mm"].values())
    assert abs(report["table_z_residual_mm"]) < 0.01


def test_calibration_landmark_rejects_the_robot_base_leds():
    """Live failure 2026-11-13: the base column's blue LED strips out-pixelled
    the real blue block and dragged the solve 146 mm off. A landmark blob must
    stand above the table plane, however many pixels it has."""
    from cap_harness.franka_real.scene_calibration import colour_top_centroid

    # Camera looking straight down from 0.5 m; plane normal toward the camera.
    plane = (np.array([0.0, 0.0, -1.0]), 0.5)
    depth = np.full((60, 80), 0.5)
    rgb = np.full((60, 80, 3), 160, dtype=np.uint8)
    blue = (40, 50, 200)
    # LED glow: the biggest blue blob, depth at the plane (zero raise).
    rgb[0:10, 0:60] = blue
    # The real block: smaller, its whole blob 0.06 m above the plane.
    rgb[25:40, 30:45] = blue
    depth[25:40, 30:45] = 0.44
    columns, rows_idx = np.meshgrid(np.arange(80), np.arange(60))
    points = np.dstack([
        (columns - 40) * depth / 100.0,
        (rows_idx - 30) * depth / 100.0,
        depth,
    ])

    centroid = colour_top_centroid(rgb, points, "blue", plane)
    raise_m = float(centroid @ plane[0] + plane[1])
    assert 0.05 < raise_m < 0.07  # the block's top, not the glow

    # With only the glow in view the solve must refuse, not guess.
    rgb[25:40, 30:45] = 160
    depth[25:40, 30:45] = 0.5
    points = np.dstack([
        (columns - 40) * depth / 100.0,
        (rows_idx - 30) * depth / 100.0,
        depth,
    ])
    with pytest.raises(ValueError, match="no plausible blue block"):
        colour_top_centroid(rgb, points, "blue", plane)


def test_station_profile_round_trips_a_scene_camera(tmp_path):
    import json

    from cap_harness.franka_real.config import load_station_config

    profile = {
        "camera": {"serial": "218622274622"},
        "scene_camera": {
            "serial": "938422073914",
            "fps": 15,
            "pose_position": [0.52, 0.31, 0.47],
            "pose_quaternion_wxyz": [0.9, 0.1, 0.1, 0.4],
            "calibrated": "test",
        },
    }
    (tmp_path / "bench-two-cams.json").write_text(json.dumps(profile))
    config = load_station_config("bench-two-cams", tmp_path)
    assert config.camera.serial == "218622274622"
    assert config.scene_camera.serial == "938422073914"
    assert config.scene_camera.pose_position == (0.52, 0.31, 0.47)


# -- earned success verdicts -------------------------------------------------


def bench_state(q=HOME) -> RobotState:
    return RobotState(
        joint_positions={"primary": np.asarray(q, dtype=np.float64)},
        joint_velocities={"primary": np.zeros(ARM_DOF)},
        end_effector_poses={
            "primary": Pose(
                position=fake_fk(q)[:3, 3],
                quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
                frame="base",
            )
        },
        gripper_positions={"primary": 1.0},
        base_frame="base",
        embodiment="franka_real",
    )


def topdown_observation(blocks, q=HOME, bleed_ring=None):
    """A synthetic nadir view at (0.45, 0, 0.60): blocks as (x, y, top_z, half).

    ``bleed_ring`` names a colour whose mask's outer pixels get the *table's*
    depth: silhouette depth-bleed, the failure that smeared a live scene-camera
    localization of a 55 mm block into a 225 mm point cloud.
    """
    from cap_harness.contracts import CameraObservation, Observation

    cam_z, f, cx, cy = 0.60, 400.0, 320.0, 240.0
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    depth = np.full((480, 640), cam_z - 0.017)
    colours = {"red": (200, 40, 40), "green": (40, 200, 40), "blue": (40, 50, 200),
               "wood": (150, 130, 100)}  # matches no colour rule; depth-only tests
    for key, (x, y, top_z, half) in blocks.items():
        colour = key.rstrip("0123456789")  # "blue2": a second blob of the same colour
        z = cam_z - top_z  # camera x = world x - 0.45, camera y = -world y
        u0 = int(cx + (x - half - 0.45) / z * f)
        u1 = int(cx + (x + half - 0.45) / z * f)
        v0 = int(cy + (-y - half) / z * f)
        v1 = int(cy + (-y + half) / z * f)
        rgb[v0:v1, u0:u1] = colours[colour]
        depth[v0:v1, u0:u1] = z
        if colour == bleed_ring:
            ring = np.full((480, 640), False)
            ring[v0:v1, u0:u1] = True
            ring[v0 + 4 : v1 - 4, u0 + 4 : u1 - 4] = False
            depth[ring] = cam_z - 0.017
    camera = CameraObservation(
        rgb=rgb,
        depth_m=depth,
        intrinsics=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]),
        frame="wrist_camera",
        camera_pose=Pose(  # 180 deg about x: optical +z looks straight down
            position=np.array([0.45, 0.0, cam_z]),
            quaternion_wxyz=np.array([0.0, 1.0, 0.0, 0.0]),
            frame="base",
        ),
    )
    return Observation(cameras={"wrist": camera}, robot_state=bench_state(q))


def test_stack_verdict_measures_height_and_survives_depth_bleed():
    from cap_harness.franka_real.success import evaluate_success

    observation = topdown_observation({
        "green": (0.46, -0.156, 0.044, 0.022),  # exposed ring under blue
        "blue": (0.46, -0.156, 0.071, 0.014),   # pile height, painted on top
    }, bleed_ring="blue")
    config = FrankaStationConfig()
    verdict, report = evaluate_success("stack_blocks", observation, config)
    assert verdict is True, report
    assert report["blue"]["top_z"] == pytest.approx(0.071, abs=0.004)
    assert report["blue_to_green_m"] < 0.02
    # The same scene is not an unstack.
    verdict, report = evaluate_success("unstack_blocks", observation, config)
    assert verdict is False and report["blue_down"] is False


def test_relation_verdicts_ask_for_the_green_nearest_blue():
    """Live failure 2026-11-14: a second green block (picked from the basket,
    standing fully visible at the pick target) out-pixelled the pile's green,
    which shows only its edges under a stacked blue. The biggest green then
    testified 'blue is 0.105 from green' on an intact stack. A relation
    predicate must match blue to the green nearest it; and for unstack the
    same choice is conservative, since a far second green would pass the
    'clear of green' check for free."""
    from cap_harness.franka_real.success import UNSTACK_CLEAR_M, evaluate_success

    config = FrankaStationConfig()
    stacked = topdown_observation({
        "green": (0.46, -0.156, 0.044, 0.022),   # the pile's green: edge ring
        "blue": (0.46, -0.156, 0.071, 0.014),
        "green2": (0.34, -0.20, 0.072, 0.020),   # the standing block, bigger
    }, bleed_ring="blue")
    verdict, report = evaluate_success("stack_blocks", stacked, config)
    assert verdict is True, report
    assert report["blue_to_green_m"] < 0.02

    # Blue sitting alone right beside the pile's green is NOT unstacked, even
    # though it is far from the second green.
    beside = topdown_observation({
        "green": (0.46, -0.156, 0.044, 0.014),
        "blue": (0.50, -0.156, 0.044, 0.014),
        "green2": (0.34, -0.20, 0.072, 0.020),
    })
    verdict, report = evaluate_success("unstack_blocks", beside, config)
    assert verdict is False, report
    assert report["blue_to_green_m"] < UNSTACK_CLEAR_M


def test_unstack_verdict_wants_blue_down_and_clear_of_green():
    from cap_harness.franka_real.success import evaluate_success

    observation = topdown_observation({
        "green": (0.46, -0.156, 0.044, 0.014),
        "blue": (0.37, 0.10, 0.044, 0.014),
        # A bigger blue blob outside the workspace box: the first live verdict
        # elected 8572 px of something blue at the robot's base over the block.
        "blue2": (0.10, 0.0, 0.12, 0.030),
    })
    config = FrankaStationConfig()
    verdict, report = evaluate_success("unstack_blocks", observation, config)
    assert verdict is True, report
    assert report["blue"]["position"][0] == pytest.approx(0.37, abs=0.01)
    assert report["blue_to_green_m"] == pytest.approx(0.272, abs=0.02)
    verdict, _ = evaluate_success("stack_blocks", observation, config)
    assert verdict is False


def test_move_red_verdict_wants_red_resting_on_clear_table():
    from cap_harness.franka_real.success import evaluate_success

    config = FrankaStationConfig()
    clear = topdown_observation({
        "red": (0.40, -0.05, 0.044, 0.014),
        "green": (0.55, 0.20, 0.044, 0.014),
        "blue": (0.30, 0.25, 0.044, 0.014),
    })
    verdict, report = evaluate_success("move_red", clear, config)
    assert verdict is True, report

    crowded = topdown_observation({
        "red": (0.52, 0.17, 0.044, 0.014),
        "green": (0.55, 0.20, 0.044, 0.014),
    })
    verdict, report = evaluate_success("move_red", crowded, config)
    assert verdict is False and report["clear_of_others"] is False


def test_reach_home_verdict_reads_the_measured_joints():
    from cap_harness.franka_real.success import evaluate_success

    config = FrankaStationConfig()
    verdict, _ = evaluate_success("reach_home", topdown_observation({}, q=HOME), config)
    assert verdict is True
    away = topdown_observation({}, q=HOME + 0.2)
    verdict, report = evaluate_success("reach_home", away, config)
    assert verdict is False and report["max_joint_deviation_rad"] > 0.1


def test_clutter_tasks_carry_goal_geometry_to_programs():
    """One source of truth: the registry's goal reaches programs through the
    extension tool and reaches check_success through the registry."""
    registry = FrankaRealTaskRegistry()
    wall = registry.resolve("build_wall", 0)
    assert wall.goal["slots"] >= 3
    assert wall.goal["surveyed"] is True  # measured 2026-11-13, no longer placeholder
    assert wall.to_manifest_record()["goal"]["wall_axis"] == "x"
    # The measured wall lines, not just the square footprint: programs need
    # them for hand clearance (the rim bump of 2026-11-13).
    for name in ("pick_from_clutter", "build_wall"):
        goal = registry.resolve(name, 0).goal
        assert goal["box_x"][0] < goal["box_x"][1]
        assert goal["box_y"][0] < goal["box_y"][1]
    _, adapter = build()
    adapter.reset("pick_from_clutter", 0)
    metadata = adapter.get_task_metadata()
    assert metadata["goal"] == dict(registry.resolve("pick_from_clutter", 0).goal)


def test_policy_steps_reach_programs_from_the_environment(monkeypatch):
    """A learned runner's execution horizon is set per run, not per file:
    CAP_HARNESS_POLICY_STEPS lands in the task metadata, None when unset."""
    from cap_harness.franka_real.adapter import POLICY_STEPS_ENV

    _, adapter = build()
    monkeypatch.delenv(POLICY_STEPS_ENV, raising=False)
    adapter.reset("pick_from_clutter", 0)
    assert adapter.get_task_context().metadata["policy_steps"] is None
    monkeypatch.setenv(POLICY_STEPS_ENV, "20")
    adapter.reset("pick_from_clutter", 1)
    assert adapter.get_task_context().metadata["policy_steps"] == 20
    monkeypatch.setenv(POLICY_STEPS_ENV, "lots")
    adapter.reset("pick_from_clutter", 2)
    assert adapter.get_task_context().metadata["policy_steps"] is None


def test_spot_mode_reaches_programs_from_the_environment(monkeypatch):
    """The varied-data campaign's random goals are chosen per run:
    CAP_HARNESS_SPOT_MODE lands in the task metadata, None when unset or blank."""
    from cap_harness.franka_real.adapter import SPOT_MODE_ENV

    _, adapter = build()
    monkeypatch.delenv(SPOT_MODE_ENV, raising=False)
    adapter.reset("pick_from_clutter", 0)
    assert adapter.get_task_context().metadata["spot_mode"] is None
    monkeypatch.setenv(SPOT_MODE_ENV, " random ")
    adapter.reset("pick_from_clutter", 1)
    assert adapter.get_task_context().metadata["spot_mode"] == "random"
    monkeypatch.setenv(SPOT_MODE_ENV, "  ")
    adapter.reset("pick_from_clutter", 2)
    assert adapter.get_task_context().metadata["spot_mode"] is None


def test_hybrid_mode_reaches_programs_from_the_environment(monkeypatch):
    from cap_harness.franka_real.adapter import HYBRID_ENV

    _, adapter = build()
    monkeypatch.delenv(HYBRID_ENV, raising=False)
    adapter.reset("pick_from_clutter", 0)
    assert adapter.get_task_context().metadata["hybrid"] is None
    monkeypatch.setenv(HYBRID_ENV, "reach_place")
    adapter.reset("pick_from_clutter", 1)
    assert adapter.get_task_context().metadata["hybrid"] == "reach_place"


def test_clutter_example_programs_pass_the_sandbox_validator():
    import ast
    from pathlib import Path

    from cap_harness.runtime import _ProgramValidator

    examples = Path(__file__).resolve().parent.parent / "examples" / "franka_real"
    for relative in (
        "pick_from_clutter/pick_from_clutter.py",
        "build_wall/build_wall.py",
        "stack_blocks/shove_stack.py",
        "stack_blocks/sort_colours.py",
        "stack_blocks/observe.py",
        "stack_blocks/touch_table.py",
        "stack_blocks/round_trip.py",
        "stack_blocks/cross_check.py",
        "stack_blocks/touch_calibrate.py",
        "stack_blocks/learned_round_trip.py",
        "stack_blocks/learned_legs.py",
        "stack_blocks/declutter.py",
        "stack_blocks/inventory.py",
    ):
        source = (examples / relative).read_text()
        _ProgramValidator().visit(ast.parse(source))  # raises on a violation


def test_build_wall_verdict_counts_depth_slab_occupancy():
    from cap_harness.franka_real.success import evaluate_success

    goal = FrankaRealTaskRegistry().resolve("build_wall", 0).goal
    config = FrankaStationConfig()
    blocks = {
        f"wood{index}": (goal["wall_start"] + index * goal["slot_pitch"],
                         goal["wall_fixed"], 0.044, 0.022)
        for index in range(goal["slots"])
    }
    verdict, report = evaluate_success("build_wall", topdown_observation(blocks), config)
    assert verdict is True, report
    assert report["slots_filled"] == goal["slots"]

    gap = dict(blocks)
    gap.pop("wood2")
    verdict, report = evaluate_success("build_wall", topdown_observation(gap), config)
    assert verdict is False
    assert report["slot_points"]["slot_2"] < report["threshold"]
    assert report["slots_filled"] == goal["slots"] - 1


def test_pick_from_clutter_verdict_wants_a_block_at_the_target():
    from cap_harness.franka_real.success import evaluate_success

    goal = FrankaRealTaskRegistry().resolve("pick_from_clutter", 0).goal
    config = FrankaStationConfig()
    tx, ty = goal["pick_target"]
    placed = topdown_observation({"wood": (tx, ty, 0.044, 0.022)})
    verdict, report = evaluate_success("pick_from_clutter", placed, config)
    assert verdict is True, report

    elsewhere = topdown_observation({"wood": (0.55, 0.25, 0.044, 0.022)})
    verdict, report = evaluate_success("pick_from_clutter", elsewhere, config)
    assert verdict is False
    assert report["points_at_target"] < report["threshold"]


def test_slab_verdict_prefers_the_scene_camera_over_a_warped_wrist_view():
    """Live phantom: the wrist's off-nadir reconstruction lifted the table
    itself into the block band (58k band points, 92 'at' an empty target).
    With a scene camera present, the slab predicate must believe it alone."""
    from cap_harness.contracts import Observation
    from cap_harness.franka_real.success import evaluate_success

    goal = FrankaRealTaskRegistry().resolve("pick_from_clutter", 0).goal
    tx, ty = goal["pick_target"]
    # The wrist sees a warped-table patch in the band exactly at the target...
    warped_wrist = topdown_observation({"wood": (tx, ty, 0.035, 0.04)})
    # ...while the calibrated scene camera sees a genuinely empty target.
    clean_scene = topdown_observation({})
    both = Observation(
        cameras={
            "wrist": warped_wrist.cameras["wrist"],
            "scene": clean_scene.cameras["wrist"],
        },
        robot_state=bench_state(),
    )
    config = FrankaStationConfig()
    verdict, report = evaluate_success("pick_from_clutter", both, config)
    assert verdict is False, report
    assert report["camera"] == "scene"
    # Without a scene camera the wrist still testifies (and is fooled): that
    # fallback is the documented cost of a one-camera station.
    verdict, report = evaluate_success("pick_from_clutter", warped_wrist, config)
    assert verdict is True and report["camera"] == "wrist"


def test_check_success_files_its_evidence_with_the_run(tmp_path):
    import json
    from types import SimpleNamespace

    env = RealFrankaEnv(
        FrankaStationConfig(),
        panda=FakePanda(),
        gripper=FakeGripper(),
        camera=SyntheticCamera(),
        fk=fake_fk,
    )
    adapter = FrankaRealAdapter(
        env, allow_physical_motion=False, run_observer=SimpleNamespace(root=tmp_path)
    )
    adapter.reset("stack_blocks", 0)
    verdict = adapter.check_success()
    assert isinstance(verdict, bool)
    report = json.loads((tmp_path / "logs" / "success-report.json").read_text())
    assert report["task"] == "stack_blocks"
    assert bool(report["verdict"]) == verdict
    assert adapter.last_success_report["task"] == "stack_blocks"


def test_observation_carries_both_cameras_when_the_station_has_two():
    from cap_harness.franka_real.config import FrankaSceneCameraConfig

    config = FrankaStationConfig(
        scene_camera=FrankaSceneCameraConfig(
            serial="x",
            pose_position=(0.52, 0.31, 0.47),
            pose_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        )
    )
    env = RealFrankaEnv(
        config,
        panda=FakePanda(),
        gripper=FakeGripper(),
        camera=SyntheticCamera(),
        scene_camera=SyntheticCamera(width=96, height=64),
        fk=fake_fk,
    )
    adapter = FrankaRealAdapter(env, allow_physical_motion=False)
    adapter.reset("observe_station", 0)
    observation = adapter.get_observation()
    assert set(observation.cameras) == {"wrist", "scene"}
    scene = observation.cameras["scene"]
    assert scene.frame == "scene_camera"
    assert scene.camera_pose.frame == "base"
    assert np.allclose(scene.camera_pose.position, [0.52, 0.31, 0.47])
    # The wrist pose rides the hand; the scene pose must not.
    assert not np.allclose(
        scene.camera_pose.position, observation.cameras["wrist"].camera_pose.position
    )


class FakePolicyHost:
    """A policy host that answers with a fixed chunk and remembers what it was asked."""

    def __init__(self, chunk):
        self.chunk = chunk
        self.requests = []
        self.resets = []

    def act(self, request):
        self.requests.append(request)
        return [list(row) for row in self.chunk]

    def reset(self, policy):
        self.resets.append(policy)


def policy_chunk_toward(target_q, width_m, length=100):
    """A chunk that ramps the joints from home to ``target_q`` and ends at ``width_m``."""
    rows = []
    for index in range(length):
        fraction = (index + 1) / length
        q = HOME + fraction * (np.asarray(target_q) - HOME)
        rows.append(list(q) + [width_m])
    return rows


def build_with_policy(chunk, allow_motion=True):
    panda = FakePanda()
    env = RealFrankaEnv(
        FrankaStationConfig(),
        panda=panda,
        gripper=FakeGripper(),
        camera=SyntheticCamera(),
        fk=fake_fk,
        impedance_controller=lambda: FakeImpedanceController(panda),
        clock=panda.clock,
    )
    host = FakePolicyHost(chunk)
    adapter = FrankaRealAdapter(env, allow_physical_motion=allow_motion, policy_client=host)
    adapter.reset("stack_blocks", 0)
    return env, adapter, host


def test_policy_chunk_sends_the_observation_and_executes_the_guarded_chunk():
    """The policy host gets what the dataset converter wrote -- joints plus
    gripper width, the hand's position, the wrench, the camera images -- and
    its chunk's first steps go through the same waypoint path as a program's,
    with the chunk's final gripper width applied after the motion."""
    target = HOME + np.array([0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    env, adapter, host = build_with_policy(policy_chunk_toward(target, 0.03))
    env._panda.batches.clear()
    result = adapter.policy_chunk(policy="dream-test", steps=5)
    assert result.ok, result.error
    assert result.steps_executed == 5
    assert host.resets == ["dream-test"]
    request = host.requests[-1]
    assert len(request["state"]) == 8 and abs(request["state"][7] - 0.08) < 1e-9
    assert len(request["ee_position"]) == 3 and len(request["force"]) == 6
    assert set(request["images"]) == {"wrist"}
    assert request["images"]["wrist"].startswith("iVBOR")  # a PNG, base64
    batch, speed = env._panda.batches[-1]
    # A straight ramp decimates to its ends; the last row is the fifth step.
    assert batch.shape[1] == ARM_DOF and abs(speed - 0.10) < 1e-9
    assert np.allclose(batch[-1], HOME + 0.05 * (target - HOME))
    assert abs(env._gripper.width - 0.03) < 1e-9
    assert result.diagnostics["gripper_moved"] is True
    assert result.diagnostics["chunk_size"] == 100
    assert [e for e in env.events if e["kind"] == "policy_chunk"][-1]["policy"] == "dream-test"
    # A second chunk does not reset the host again, and leaves a gripper
    # already at the chunk's width alone.
    again = adapter.policy_chunk(policy="dream-test", steps=5)
    assert again.ok and host.resets == ["dream-test"]
    assert again.diagnostics["gripper_moved"] is False


def test_policy_chunk_is_refused_by_the_workspace_guard_before_anything_moves():
    """A chunk whose waypoints leave the box never reaches the plant: the
    policy proposes, the bench's bounds dispose."""
    far = HOME + np.array([9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    chunk = [list(far) + [0.08]] * 100  # every row of the chunk is out of bounds
    env, adapter, host = build_with_policy(chunk)
    env._panda.batches.clear()
    result = adapter.policy_chunk(steps=10)
    assert not result.ok
    assert result.error.code == ErrorCode.SAFETY_INTERLOCK
    assert result.error.recoverable is True
    assert env._panda.batches == []
    assert np.allclose(env._panda.q, HOME)


def test_policy_chunk_needs_motion_authorization_and_a_live_host():
    env, adapter, host = build_with_policy(policy_chunk_toward(HOME, 0.08), allow_motion=False)
    denied = adapter.policy_chunk(steps=10)
    assert not denied.ok and denied.error.code == ErrorCode.SAFETY_INTERLOCK
    assert host.requests == []

    class DeadHost:
        def act(self, request):
            raise ConnectionError("connection refused")

        def reset(self, policy):
            pass

    env, adapter, _ = build_with_policy([])
    adapter._policy_client = DeadHost()
    env._panda.batches.clear()
    dead = adapter.policy_chunk(steps=10)
    assert not dead.ok and dead.error.code == ErrorCode.EXECUTION_FAILED
    assert "connection refused" in dead.error.message
    assert env._panda.batches == []
    bad = adapter.policy_chunk(steps=0)
    assert not bad.ok and bad.error.code == ErrorCode.INVALID_REQUEST


def test_policy_chunk_closes_the_gripper_where_the_chunk_does_not_after_it():
    # Down to a grasp, close, then lift: the close must happen at the bottom.
    target_low = HOME + np.array([0.05, 0.08, 0.0, 0.05, 0.0, 0.02, 0.0])
    down = policy_chunk_toward(target_low, 0.08, length=50)
    lift = []
    for index in range(50):
        fraction = (index + 1) / 50
        q = target_low + fraction * (HOME - target_low)
        lift.append(list(q) + [0.02])
    env, adapter, host = build_with_policy(down + lift)
    env._panda.batches.clear()

    result = adapter.policy_chunk(policy="current", steps=100)

    assert result.ok, result.error
    assert result.diagnostics["segments"] == 2
    assert result.diagnostics["gripper_moves"] == 1
    # Two motions: down to the grasp row, then the lift; the gripper closed between them.
    assert len(env._panda.batches) == 2
    first, _ = env._panda.batches[0]
    second, _ = env._panda.batches[1]
    # The first motion ends at the row where the width changes (the first lift
    # row carries the close), the second ends back at home.
    assert np.allclose(first.reshape(-1, 7)[-1], lift[0][:7], atol=1e-6)
    assert np.allclose(second.reshape(-1, 7)[-1], HOME, atol=1e-6)


def test_policy_chunk_at_the_floor_does_not_move_but_may_close():
    # The hand is at the floor and the chunk would take it lower: no motion,
    # but the gripper change in the chunk is applied. The fake arm never
    # reaches the table, so the env reports every pose 1 cm above it.
    closing = [list(row[:7]) + [0.02] for row in policy_chunk_toward(HOME, 0.08)]
    env, adapter, host = build_with_policy(closing)
    low = np.eye(4)
    low[:3, 3] = [0.5, 0.0, 0.010]
    env.fk_matrix = lambda q: low
    env._panda.batches.clear()
    result = adapter.policy_chunk(policy="current", steps=100)
    assert result.ok, result.error
    assert result.diagnostics["floored_at_step"] == 0
    assert result.diagnostics["gripper_moved"] is True
    assert env._panda.batches == []


def test_policy_chunk_holds_a_release_above_release_max_z():
    # Carrying a block (jaws at 3 cm), the policy opens them: with the hand
    # 30 cm up and release_max_z 8 cm the jaws stay shut and the rows are
    # counted; with the hand 5 cm up they open (hybrid run 4954 threw a block
    # off the bench from 45 cm).
    target = HOME + np.array([0.1, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
    for z, opens in ((0.30, False), (0.05, True)):
        env, adapter, host = build_with_policy(policy_chunk_toward(target, 0.08))
        env._gripper.width = 0.03
        pose = np.eye(4)
        pose[:3, 3] = [0.5, 0.0, z]
        env.fk_matrix = lambda q, pose=pose: pose
        result = adapter.policy_chunk(policy="current", steps=10, release_max_z=0.08)
        assert result.ok, result.error
        assert (abs(env._gripper.width - 0.08) < 1e-9) is opens
        assert (result.diagnostics["release_held"] == 0) is opens
        if not opens:
            assert result.diagnostics["release_held"] == 10
            assert abs(env._gripper.width - 0.03) < 1e-9
    # Jaws shut on nothing (0 cm): the opening goes ahead even 30 cm up, so the
    # policy can try again (run 2536).
    env, adapter, host = build_with_policy(policy_chunk_toward(target, 0.08))
    env._gripper.width = 0.0
    pose = np.eye(4)
    pose[:3, 3] = [0.5, 0.0, 0.30]
    env.fk_matrix = lambda q, pose=pose: pose
    result = adapter.policy_chunk(policy="current", steps=10, release_max_z=0.08)
    assert result.ok and result.diagnostics["release_held"] == 0
    assert abs(env._gripper.width - 0.08) < 1e-9
    # Without the argument nothing is held, as before.
    env, adapter, host = build_with_policy(policy_chunk_toward(target, 0.08))
    env._gripper.width = 0.03
    result = adapter.policy_chunk(policy="current", steps=10)
    assert result.ok and result.diagnostics["release_held"] == 0
    assert abs(env._gripper.width - 0.08) < 1e-9


def test_policy_chunk_holds_a_close_above_close_max_z():
    # Jaws open (8 cm), the policy closes them: with the hand 12 cm up and
    # close_max_z 7 cm the jaws stay open and the rows are counted; with the
    # hand 4 cm up they close (v4 closed on empty air 11-16 cm up, runs 2302,
    # 2310).
    target = HOME + np.array([0.1, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
    for z, closes in ((0.12, False), (0.04, True)):
        env, adapter, host = build_with_policy(policy_chunk_toward(target, 0.02))
        env._gripper.width = 0.08
        pose = np.eye(4)
        pose[:3, 3] = [0.5, 0.0, z]
        env.fk_matrix = lambda q, pose=pose: pose
        result = adapter.policy_chunk(policy="current", steps=10, close_max_z=0.07)
        assert result.ok, result.error
        # The fake gripper's grasp stops on its block at 2.8 cm.
        assert (env._gripper.width < 0.05) is closes
        assert (result.diagnostics["close_held"] == 0) is closes
        if not closes:
            assert result.diagnostics["close_held"] == 10
            assert abs(env._gripper.width - 0.08) < 1e-9
    # A chunk that starts half shut (4.5 cm), opens, then closes a little: the
    # close is held up high although it ends near where the chunk started
    # (run 2504).
    rows = policy_chunk_toward(target, 0.08, length=10)
    for index, width in enumerate([0.075] * 3 + [0.042] * 7):
        rows[index][7] = width
    env, adapter, host = build_with_policy(rows)
    env._gripper.width = 0.045
    pose = np.eye(4)
    pose[:3, 3] = [0.5, 0.0, 0.11]
    env.fk_matrix = lambda q, pose=pose: pose
    result = adapter.policy_chunk(policy="current", steps=10, close_max_z=0.07)
    assert result.ok, result.error
    assert result.diagnostics["close_held"] == 7
    assert env._gripper.width > 0.07
    # Without the argument nothing is held, as before.
    env, adapter, host = build_with_policy(policy_chunk_toward(target, 0.02))
    env._gripper.width = 0.08
    result = adapter.policy_chunk(policy="current", steps=10)
    assert result.ok and result.diagnostics["close_held"] == 0
    assert env._gripper.width < 0.05


def test_policy_chunk_stops_at_the_floor_and_closes_there():
    # Down, close at the bottom, lift: with the bottom below the floor, the arm
    # stops at the last row above it and the gripper closes there; no lift.
    target_low = HOME + np.array([0.05, 0.08, 0.0, 0.05, 0.0, 0.02, 0.0])
    down = policy_chunk_toward(target_low, 0.08, length=50)
    lift = []
    for index in range(50):
        fraction = (index + 1) / 50
        q = target_low + fraction * (HOME - target_low)
        lift.append(list(q) + [0.02])
    env, adapter, host = build_with_policy(down + lift)
    real_fk = env.fk_matrix

    def fk(q):
        m = np.array(real_fk(q), dtype=float)
        # rows past 40 of the descent are "below the floor"
        if np.allclose(q, np.asarray(down[40][:7])) or float(np.linalg.norm(np.asarray(q) - target_low)) < float(
            np.linalg.norm(np.asarray(down[40][:7]) - target_low)
        ):
            m[2, 3] = 0.010
        return m

    env.fk_matrix = fk
    env._panda.batches.clear()
    result = adapter.policy_chunk(policy="current", steps=100)
    assert result.ok, result.error
    assert result.diagnostics["floored_at_step"] == 40
    assert result.diagnostics["gripper_moves"] == 1
    sent, _ = env._panda.batches[-1]
    assert np.allclose(sent.reshape(-1, 7)[-1], down[39][:7], atol=1e-6)


def test_policy_chunk_passes_an_instruction_to_the_host():
    env, adapter, host = build_with_policy(policy_chunk_toward(HOME, 0.08))
    adapter.policy_chunk(policy="current", steps=10,
                         instruction="carry the blue block from (52, -15) to (53, 0)")
    assert host.requests[-1]["instruction"] == "carry the blue block from (52, -15) to (53, 0)"
    adapter.policy_chunk(policy="current", steps=10)
    assert "instruction" not in host.requests[-1]
