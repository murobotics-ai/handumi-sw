"""Local-relative conversion must follow the hand along the robot's own axes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from handumi.dataset.raw import LEFT_POSE_SLICE, RIGHT_POSE_SLICE
from handumi.retargeting.handumi_to_robot import VR_TO_ROBOT
from handumi.scripts import conversion

HOME_LEFT = np.array([0.3, 0.2, 0.4, 0.0, 0.6, 0.0, 0.8], dtype=np.float32)
HOME_RIGHT = np.array([0.3, -0.2, 0.4, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)


class _ExactSolver:
    """Reach every target exactly; the "joints" are the two commanded poses."""

    def __init__(self, config) -> None:
        pass

    def fk_pose7(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return q[:7].copy(), q[7:].copy()

    def ik(self, q, *, left_pose, right_pose) -> np.ndarray:
        return np.concatenate([*left_pose, *right_pose]).astype(np.float32)


@pytest.mark.parametrize("device", ["meta", "pico"])
@pytest.mark.parametrize(
    "robot_motion", [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1)]
)
def test_local_relative_conversion_follows_hand_in_robot_axes(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    robot_motion: tuple[float, float, float],
) -> None:
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            home_q=np.concatenate([HOME_LEFT, HOME_RIGHT]),
            gripper_max_width_m=0.1,
        ),
        solver_cls=_ExactSolver,
        finger_joints={},
    )
    monkeypatch.setattr(conversion, "load_embodiment", lambda name: runtime)
    monkeypatch.setattr(
        conversion, "_solver_config", lambda *_: SimpleNamespace(max_reach=None)
    )

    # Move the hand along `robot_motion`, written in the headset's world axes.
    robot_from_headset = VR_TO_ROBOT if device == "pico" else np.eye(3)
    motion = np.linspace(0.0, 1.0, 5)[:, None] * (
        robot_from_headset.T @ np.asarray(robot_motion)
    )
    start = np.array([0.1, 1.2, -0.3, 0.1, -0.2, 0.3, 0.9])
    start[3:] /= np.linalg.norm(start[3:])
    states = np.zeros((len(motion), 16), dtype=np.float32)
    for pose_slice in (LEFT_POSE_SLICE, RIGHT_POSE_SLICE):
        states[:, pose_slice] = start
        states[:, pose_slice][:, :3] += motion

    args = conversion.build_parser().parse_args(["dataset", "--raw-controller-debug"])
    args.controller_device = device
    args.retarget_mode = "local-relative"
    q, _ = conversion.solve_joint_trajectory_from_raw_states(args=args, states=states)

    for home, achieved in ((HOME_LEFT, q[-1, :7]), (HOME_RIGHT, q[-1, 7:])):
        np.testing.assert_allclose(achieved[:3] - home[:3], robot_motion, atol=1e-5)
        # the wrist did not turn, so the gripper must not either
        assert abs(float(achieved[3:] @ home[3:])) == pytest.approx(1.0, abs=1e-5)
