"""In-process IK for the Franka Panda through panda_py's analytical solver.

panda_py ships Franka's closed-form 7-DOF solution parameterized by the wrist
joint, so a station needs no GPU planning service to resolve a pose: the
solver runs in-process and the answer is checked against the same forward
kinematics the plant's workspace guard uses. A pose the solver cannot reach,
or reaches only outside the joint limits, is a typed ``IK_FAILED`` --
never a substituted nearby pose.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from cap_harness.contracts import IKResult, Pose, RobotState
from cap_harness.errors import ApiError, ErrorCode

ARM_DOF = 7
POSITION_TOLERANCE_M = 0.005

PANDA_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
PANDA_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
IK_LIMIT_MARGIN_RAD = 0.08  # a solution closer than this to any joint stop is a last resort
IK_CLEAR_SWING_RAD = 2.0    # a clear solution farther than this from the seed is not worth the swing
REFINE_FROM_MISS_M = 0.05   # a closed-form answer missing by less than this is polished, not dropped
REFINE_ITERATIONS = 60
REFINE_STEP_RAD = 1e-6
REFINE_DAMPING = 0.02
REFINE_MAX_STEP_RAD = 0.2
"""The canonical elbow-up branch. The analytical solver returns the branch its
seed is in, and an arm that has wound into another branch over a long run
(live, run 0229: shoulder at -105 degrees, forearm turned back) can find no
in-limit solution there for poses it reached minutes earlier. A pose the
measured seed cannot reach is tried again from here before it is refused."""


class FrankaIKProvider:
    """IKProvider over ``panda_py.ik``, seeded from the measured state."""

    def __init__(
        self,
        ik: Optional[Callable[..., Any]] = None,
        fk: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        ik_full: Optional[Callable[..., Any]] = None,
    ) -> None:
        if ik is None or fk is None:
            import panda_py

            ik = ik or panda_py.ik
            fk = fk or panda_py.fk
            ik_full = ik_full or getattr(panda_py, "ik_full", None)
        self._ik = ik
        self._fk = fk
        # Every branch at each wrist angle, not only the seed's. The
        # case-consistent ik() keeps to the seed's branch, and near a branch
        # boundary that branch exists only at the seed's own q_7: an arm at
        # q = (-2.29, -1.51, 1.80, -1.98, 1.59, 1.82, 0.96), every joint
        # 0.26 rad or more from its stop, got NaN from ik() at every q_7 on
        # the sweep's grid, even for the pose it was holding. The fallback
        # seed from home then found the far branch, and the straight lift
        # after a place planned a swing up to z 0.71, which the workspace
        # guard refused (runs 1419 and 1443, 2026-11-26). ik_full found the
        # lift 0.70 rad away.
        self._ik_full = ik_full

    def solve_ik(
        self, target_pose: Pose, robot_state: RobotState, *, arm: str = "primary"
    ) -> IKResult:
        def failure(code: ErrorCode, message: str) -> IKResult:
            return IKResult(
                ok=False,
                arm=arm,
                error=ApiError(code=code, message=message),
                embodiment=robot_state.embodiment,
            )

        if arm not in robot_state.joint_positions:
            return failure(ErrorCode.INVALID_REQUEST, f"robot state has no arm {arm!r}")
        seed = np.asarray(robot_state.joint_positions[arm], dtype=np.float64)
        if seed.shape != (ARM_DOF,):
            return failure(
                ErrorCode.INVALID_REQUEST, "the Franka solver needs a 7-DOF seed state"
            )
        if target_pose.frame != robot_state.base_frame:
            return failure(
                ErrorCode.INVALID_REQUEST,
                f"target frame {target_pose.frame!r} is not the robot base frame "
                f"{robot_state.base_frame!r}",
            )
        matrix = np.asarray(target_pose.as_matrix(), dtype=np.float64)

        seeded_from = "measured"
        swept = self._sweep(matrix, seed)
        if isinstance(swept, IKResult):
            return swept
        best, best_cost = swept
        if best is None:
            seeded_from = "home"
            swept = self._sweep(matrix, PANDA_HOME)
            if isinstance(swept, IKResult):
                return swept
            best, best_cost = swept
        if best is None:
            return failure(
                ErrorCode.IK_UNREACHABLE,
                "no in-limit solution at any wrist angle reaches the requested pose",
            )
        reached = np.asarray(self._fk(best))[:3, 3]
        residual = float(np.linalg.norm(reached - matrix[:3, 3]))
        return IKResult(
            ok=True,
            joint_positions=best,
            arm=arm,
            diagnostics={
                "position_residual_mm": round(residual * 1000, 3),
                "q7": round(float(best[6]), 4),
                "seed_distance_rad": round(float(np.linalg.norm(best - seed)), 4),
                "seeded_from": seeded_from,
            },
            embodiment=robot_state.embodiment,
        )

    def _sweep(self, matrix: np.ndarray, seed: np.ndarray):
        """The valid solution nearest ``seed`` over the wrist joint's range.

        q_7 parameterizes Franka's redundancy, and the right value depends on
        the requested orientation: a down-grasp turned 48 degrees needs the
        wrist turned with it, so pinning q_7 at the seed's value makes every
        rotated pose "unreachable" (found live, first stack attempt).
        Returns ``(best, cost)`` with ``best`` None when nothing in the seed's
        branch is valid, or an ``IKResult`` failure when the solver itself
        raised.
        """
        best: np.ndarray | None = None
        best_cost = float("inf")
        cramped: np.ndarray | None = None  # the nearest solution hard against a stop
        cramped_cost = float("inf")
        grid = np.arange(PANDA_LOWER[6] + 0.05, PANDA_UPPER[6] - 0.05 + 1e-9, 0.1)
        first_q7 = grid[0]
        for q7 in grid:
            try:
                candidate = np.asarray(
                    self._ik(matrix, q_init=seed, q_7=float(q7)), dtype=np.float64
                ).reshape(ARM_DOF)
            except TypeError:
                try:
                    candidate = np.asarray(self._ik(matrix), dtype=np.float64).reshape(ARM_DOF)
                except Exception as exc:
                    return IKResult(
                        ok=False,
                        error=ApiError(
                            code=ErrorCode.IK_FAILED, message=f"{type(exc).__name__}: {exc}"
                        ),
                    )
            except Exception as exc:
                return IKResult(
                    ok=False,
                    error=ApiError(
                        code=ErrorCode.IK_FAILED, message=f"{type(exc).__name__}: {exc}"
                    ),
                )
            candidates = [candidate]
            if self._ik_full is not None:
                try:
                    full = np.asarray(
                        self._ik_full(matrix, q_init=seed, q_7=float(q7)), dtype=np.float64
                    ).reshape(-1, ARM_DOF)
                    candidates.extend(full)
                except Exception:
                    pass  # the seed's branch alone, as before
            # Near the shoulder singularity (joint 2 at zero, joints 1 and 3
            # on one axis) the closed form collapses to j1 = j2 = 0 and misses
            # by 13 mm, and every other wrist angle gives a wound branch with
            # the base at +-1.3-2.2 rad. A hover at (0.556, 0.03, 0.33), hand
            # square, sits exactly there; the sweep took the wound branch, the
            # arm ratcheted toward the base's stop over the legs, and moves in
            # that branch stopped short with force spikes (runs 1866, 1868,
            # 1898) or left no grasp clear of the stops (1899). A near miss is
            # polished numerically instead of dropped.
            for near in list(candidates):
                if not np.all(np.isfinite(near)):
                    continue
                miss = float(np.linalg.norm(np.asarray(self._fk(near))[:3, 3] - matrix[:3, 3]))
                if POSITION_TOLERANCE_M < miss < REFINE_FROM_MISS_M:
                    refined = self._refine(matrix, near)
                    if refined is not None:
                        candidates.append(refined)
            if q7 == first_q7:
                # The solution continuous with where the arm is, whatever the
                # closed form's parameterization does near a singularity.
                refined = self._refine(matrix, seed)
                if refined is not None:
                    candidates.append(refined)
            for candidate in candidates:
                if not np.all(np.isfinite(candidate)):
                    continue
                if np.any(candidate < PANDA_LOWER - 1e-9) or np.any(candidate > PANDA_UPPER + 1e-9):
                    continue
                transform = np.asarray(self._fk(candidate))
                if float(np.linalg.norm(transform[:3, 3] - matrix[:3, 3])) > POSITION_TOLERANCE_M:
                    continue
                # Orientation must survive too: a pose is position AND rotation.
                alignment = float(np.trace(transform[:3, :3].T @ matrix[:3, :3]))
                if alignment < 1.0 + 2.0 * np.cos(np.deg2rad(3.0)):
                    continue
                cost = float(np.linalg.norm(candidate - seed))
                # A solution hard against a joint stop is one the motion generator
                # will not converge at (run 0445: base and wrist 0.04 rad from
                # their limits, three refusals, no reflex). Prefer a solution that
                # keeps IK_LIMIT_MARGIN_RAD clear, as long as it lies within
                # IK_CLEAR_SWING_RAD of the seed: the clear alternative for 0445's
                # pose was the other base branch, 6.4 rad away, a swing the
                # workspace guard would refuse anyway.
                margin = float(np.min(np.minimum(candidate - PANDA_LOWER, PANDA_UPPER - candidate)))
                if margin < IK_LIMIT_MARGIN_RAD:
                    if cost < cramped_cost:
                        cramped, cramped_cost = candidate, cost
                    continue
                if cost < best_cost:
                    best, best_cost = candidate, cost
        if best is None or (cramped is not None and best_cost > IK_CLEAR_SWING_RAD and cramped_cost < best_cost):
            return cramped, cramped_cost
        return best, best_cost

    def _refine(self, matrix: np.ndarray, start: np.ndarray) -> Optional[np.ndarray]:
        """Damped least squares from ``start`` to the pose, on a finite-difference
        Jacobian of the same FK the checks use. Returns the joints when they
        reach the pose to a micrometre and a microradian, else None; the
        caller's checks still decide whether the answer is used."""
        q = np.clip(np.asarray(start, dtype=np.float64).copy(), PANDA_LOWER, PANDA_UPPER)
        target_p = matrix[:3, 3]
        target_r = matrix[:3, :3]

        def error(transform: np.ndarray) -> np.ndarray:
            rotation = transform[:3, :3]
            spin = 0.5 * sum(np.cross(rotation[:, i], target_r[:, i]) for i in range(3))
            return np.concatenate([target_p - transform[:3, 3], spin])

        for _ in range(REFINE_ITERATIONS):
            transform = np.asarray(self._fk(q), dtype=np.float64)
            e = error(transform)
            if np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-6:
                return q
            jacobian = np.empty((6, ARM_DOF))
            for j in range(ARM_DOF):
                nudged = q.copy()
                nudged[j] += REFINE_STEP_RAD
                jacobian[:, j] = (e - error(np.asarray(self._fk(nudged), dtype=np.float64))) / REFINE_STEP_RAD
            step = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + REFINE_DAMPING**2 * np.eye(6), e
            )
            norm = float(np.linalg.norm(step))
            if norm > REFINE_MAX_STEP_RAD:
                step *= REFINE_MAX_STEP_RAD / norm
            q = np.clip(q + step, PANDA_LOWER, PANDA_UPPER)
        return None


__all__ = ["FrankaIKProvider"]
