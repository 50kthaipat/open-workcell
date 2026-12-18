from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np
from numpy.typing import NDArray

from open_workcell.core.models import InspectionVerdict
from open_workcell.robotics.spec import (
    ARM_JOINT_NAMES,
    CONVEYOR_PICK_SITE_NAME,
    EE_SITE_NAME,
    GOOD_BIN_SITE_NAME,
    GRIPPER_JOINT_NAMES,
    REJECT_BIN_SITE_NAME,
    WorkcellConfig,
    workpiece_body_name,
)

TOP_DOWN_ROTATION: NDArray[np.float64] = np.diag([-1.0, 1.0, -1.0])


class PickAndPlacePhase(StrEnum):
    IDLE = "IDLE"
    APPROACH_PICK = "APPROACH_PICK"
    DESCEND_PICK = "DESCEND_PICK"
    CLOSE_GRIP = "CLOSE_GRIP"
    LIFT = "LIFT"
    TRANSIT_PLACE = "TRANSIT_PLACE"
    DESCEND_PLACE = "DESCEND_PLACE"
    OPEN_GRIP = "OPEN_GRIP"
    RETRACT = "RETRACT"
    DONE = "DONE"


@dataclass(frozen=True)
class IKConfig:
    site_name: str = EE_SITE_NAME
    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    damping: float = 0.03
    step_scale: float = 0.65
    max_step_rad: float = 0.20
    rot_weight: float = 0.5
    pos_tol_m: float = 1e-4
    rot_tol_rad: float = 1e-3
    max_iterations: int = 250


@dataclass(frozen=True)
class IKResult:
    qpos: NDArray[np.float64]
    converged: bool
    pos_err_m: float
    rot_err_rad: float
    iterations: int


@dataclass(frozen=True)
class PhasePlan:
    next_phase: PickAndPlacePhase
    q_start: NDArray[np.float64]
    q_end: NDArray[np.float64]
    grip_start: float
    grip_end: float
    duration_steps: int


def resolve_bin_site(verdict: InspectionVerdict) -> str:
    if verdict == InspectionVerdict.PASS:
        return GOOD_BIN_SITE_NAME
    if verdict.value.startswith("REJECT_"):
        return REJECT_BIN_SITE_NAME
    raise ValueError(f"Unsupported verdict for pick-and-place routing: {verdict}")


def interpolate_min_jerk(
    start: NDArray[np.float64] | float,
    end: NDArray[np.float64] | float,
    step_idx: int,
    total_steps: int,
) -> NDArray[np.float64] | float:
    if total_steps <= 0:
        return end
    tau = float(np.clip(step_idx / total_steps, 0.0, 1.0))
    scale = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return start + scale * (end - start)


class DampedLeastSquaresIK:
    """World-frame damped least-squares Jacobian IK solver via mujoco.mj_jacSite."""

    def __init__(self, model: mujoco.MjModel, config: IKConfig | None = None) -> None:
        self._model = model
        self._config = config or IKConfig()
        self._site_id = int(model.site(self._config.site_name).id)
        self._dof_indices = [int(model.joint(name).dofadr[0]) for name in self._config.joint_names]
        self._q_min = np.array(
            [float(model.joint(name).range[0]) for name in self._config.joint_names],
            dtype=np.float64,
        )
        self._q_max = np.array(
            [float(model.joint(name).range[1]) for name in self._config.joint_names],
            dtype=np.float64,
        )
        self._scratch = mujoco.MjData(model)

    def _evaluate_site(
        self, q: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        for name, val in zip(self._config.joint_names, q, strict=True):
            self._scratch.joint(name).qpos[0] = float(val)
        mujoco.mj_fwdPosition(self._model, self._scratch)
        view = self._scratch.site(self._config.site_name)
        return (
            np.asarray(view.xpos, dtype=np.float64).copy(),
            np.asarray(view.xmat, dtype=np.float64).copy(),
        )

    def _prepare_seed(
        self,
        tgt_pos: NDArray[np.float64],
        target_mat: NDArray[np.float64] | None,
        q_init: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        if q_init is None:
            q_seed = 0.5 * (self._q_min + self._q_max)
        else:
            q_seed = np.asarray(q_init, dtype=np.float64).reshape(len(self._config.joint_names))
            q_seed = q_seed.copy()
            r_xy = float(np.hypot(tgt_pos[0], tgt_pos[1]))
            if r_xy > 0.08:
                desired_pan = float(np.arctan2(tgt_pos[1], tgt_pos[0]))
                delta_pan = desired_pan - q_seed[0]
                q_seed[0] = desired_pan
                if target_mat is not None and len(q_seed) >= 6:
                    wrapped = (q_seed[5] + delta_pan + np.pi) % (2.0 * np.pi) - np.pi
                    q_seed[5] = float(np.clip(wrapped, self._q_min[5], self._q_max[5]))
        return np.clip(q_seed, self._q_min, self._q_max)

    @staticmethod
    def _world_rot_error(
        cur_mat: NDArray[np.float64],
        tgt_mat_3: NDArray[np.float64],
        err_quat: NDArray[np.float64],
        err_rot: NDArray[np.float64],
    ) -> float:
        r_err = tgt_mat_3 @ cur_mat.reshape(3, 3).T
        mujoco.mju_mat2Quat(err_quat, r_err.reshape(9))
        mujoco.mju_quat2Vel(err_rot, err_quat, 1.0)
        return float(np.linalg.norm(err_rot))

    def _dls_step(
        self,
        q: NDArray[np.float64],
        tgt_pos: NDArray[np.float64],
        tgt_mat_3: NDArray[np.float64] | None,
        jacp: NDArray[np.float64],
        jacr: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float, float, bool]:
        cfg = self._config
        cur_pos, cur_mat = self._evaluate_site(q)
        err_pos = tgt_pos - cur_pos
        pos_err = float(np.linalg.norm(err_pos))

        mujoco.mj_jacSite(self._model, self._scratch, jacp, jacr, self._site_id)
        j_pos = jacp[:, self._dof_indices]

        if tgt_mat_3 is not None:
            err_quat = np.zeros(4, dtype=np.float64)
            err_rot = np.zeros(3, dtype=np.float64)
            rot_err = self._world_rot_error(cur_mat, tgt_mat_3, err_quat, err_rot)
            if pos_err <= cfg.pos_tol_m and rot_err <= cfg.rot_tol_rad:
                return q, pos_err, rot_err, True
            j_rot = jacr[:, self._dof_indices]
            jac = np.vstack([j_pos, cfg.rot_weight * j_rot])
            err = np.concatenate([err_pos, cfg.rot_weight * err_rot])
        else:
            rot_err = 0.0
            if pos_err <= cfg.pos_tol_m:
                return q, pos_err, rot_err, True
            jac = j_pos
            err = err_pos

        reg = (cfg.damping**2) * np.eye(jac.shape[0], dtype=np.float64)
        dq = jac.T @ np.linalg.solve(jac @ jac.T + reg, err)
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm > cfg.max_step_rad:
            dq = dq * (cfg.max_step_rad / dq_norm)
        q_next = np.clip(q + cfg.step_scale * dq, self._q_min, self._q_max)
        return q_next, pos_err, rot_err, False

    def solve(
        self,
        target_pos: NDArray[np.float64],
        target_mat: NDArray[np.float64] | None = None,
        q_init: NDArray[np.float64] | None = None,
    ) -> IKResult:
        cfg = self._config
        tgt_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tgt_mat_3 = (
            np.asarray(target_mat, dtype=np.float64).reshape(3, 3)
            if target_mat is not None
            else None
        )
        q = self._prepare_seed(tgt_pos, target_mat, q_init)
        jacp = np.zeros((3, int(self._model.nv)), dtype=np.float64)
        jacr = np.zeros((3, int(self._model.nv)), dtype=np.float64)

        iters = 0
        for iteration in range(1, cfg.max_iterations + 1):
            iters = iteration
            q, _, _, done = self._dls_step(q, tgt_pos, tgt_mat_3, jacp, jacr)
            if done:
                break

        cur_pos, cur_mat = self._evaluate_site(q)
        pos_err = float(np.linalg.norm(tgt_pos - cur_pos))
        if tgt_mat_3 is not None:
            err_quat = np.zeros(4, dtype=np.float64)
            err_rot = np.zeros(3, dtype=np.float64)
            rot_err = self._world_rot_error(cur_mat, tgt_mat_3, err_quat, err_rot)
            converged = pos_err <= cfg.pos_tol_m and rot_err <= cfg.rot_tol_rad
        else:
            rot_err = 0.0
            converged = pos_err <= cfg.pos_tol_m

        return IKResult(
            qpos=q,
            converged=converged,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            iterations=iters,
        )


class PickAndPlaceController:
    """Phase-driven 6-DoF pick-and-place trajectory generator for ActuatorCommandFrame."""

    def __init__(
        self,
        model: mujoco.MjModel,
        workcell_config: WorkcellConfig | None = None,
        ik_solver: DampedLeastSquaresIK | None = None,
    ) -> None:
        self._wc_cfg = workcell_config or WorkcellConfig()
        self._ik = ik_solver or DampedLeastSquaresIK(model)
        self._phase = PickAndPlacePhase.IDLE
        self._plans: dict[PickAndPlacePhase, PhasePlan] = {}
        self._step_in_phase = 0
        self._hold_q = np.array(self._wc_cfg.home_qpos, dtype=np.float64)
        self._hold_grip = self._wc_cfg.gripper_open_pos

    @property
    def phase(self) -> PickAndPlacePhase:
        return self._phase

    @property
    def is_busy(self) -> bool:
        return self._phase not in (PickAndPlacePhase.IDLE, PickAndPlacePhase.DONE)

    def reset(self) -> None:
        self._phase = PickAndPlacePhase.IDLE
        self._plans.clear()
        self._step_in_phase = 0
        self._hold_q = np.array(self._wc_cfg.home_qpos, dtype=np.float64)
        self._hold_grip = self._wc_cfg.gripper_open_pos

    def _solve_waypoint(
        self, pos: NDArray[np.float64], q_seed: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        res = self._ik.solve(pos, target_mat=TOP_DOWN_ROTATION, q_init=q_seed)
        if res.pos_err_m > 0.005 or res.rot_err_rad > 0.05:
            raise RuntimeError(
                f"IK failed to reach waypoint {pos.tolist()}: "
                f"pos_err={res.pos_err_m:.4f} m, rot_err={res.rot_err_rad:.4f} rad"
            )
        return res.qpos

    def start(
        self,
        data: mujoco.MjData,
        verdict: InspectionVerdict,
        *,
        workpiece_index: int = 0,
        pick_site: str = CONVEYOR_PICK_SITE_NAME,
    ) -> None:
        bin_site = resolve_bin_site(verdict)
        pick_pos = np.asarray(data.site(pick_site).xpos, dtype=np.float64).copy()
        wp_pos = np.asarray(
            data.body(workpiece_body_name(workpiece_index)).xpos, dtype=np.float64
        ).copy()
        pick_pos[0] = wp_pos[0]
        pick_pos[1] = wp_pos[1]
        bin_pos = np.asarray(data.site(bin_site).xpos, dtype=np.float64).copy()

        q_start = np.array(
            [float(data.joint(name).qpos[0]) for name in ARM_JOINT_NAMES], dtype=np.float64
        )
        q_approach = self._solve_waypoint(pick_pos + np.array([0.0, 0.0, 0.14]), q_start)
        q_descend = self._solve_waypoint(pick_pos, q_approach)
        q_lift = self._solve_waypoint(pick_pos + np.array([0.0, 0.0, 0.20]), q_descend)
        q_transit = self._solve_waypoint(bin_pos + np.array([0.0, 0.0, 0.26]), q_lift)
        q_place = self._solve_waypoint(bin_pos, q_transit)
        q_retract = np.array(self._wc_cfg.home_qpos, dtype=np.float64)

        g_open = self._wc_cfg.gripper_open_pos
        g_closed = self._wc_cfg.gripper_closed_pos

        self._plans = {
            PickAndPlacePhase.APPROACH_PICK: PhasePlan(
                PickAndPlacePhase.DESCEND_PICK, q_start, q_approach, g_open, g_open, 250
            ),
            PickAndPlacePhase.DESCEND_PICK: PhasePlan(
                PickAndPlacePhase.CLOSE_GRIP, q_approach, q_descend, g_open, g_open, 200
            ),
            PickAndPlacePhase.CLOSE_GRIP: PhasePlan(
                PickAndPlacePhase.LIFT, q_descend, q_descend, g_open, g_closed, 180
            ),
            PickAndPlacePhase.LIFT: PhasePlan(
                PickAndPlacePhase.TRANSIT_PLACE, q_descend, q_lift, g_closed, g_closed, 220
            ),
            PickAndPlacePhase.TRANSIT_PLACE: PhasePlan(
                PickAndPlacePhase.DESCEND_PLACE, q_lift, q_transit, g_closed, g_closed, 350
            ),
            PickAndPlacePhase.DESCEND_PLACE: PhasePlan(
                PickAndPlacePhase.OPEN_GRIP, q_transit, q_place, g_closed, g_closed, 240
            ),
            PickAndPlacePhase.OPEN_GRIP: PhasePlan(
                PickAndPlacePhase.RETRACT, q_place, q_place, g_closed, g_open, 180
            ),
            PickAndPlacePhase.RETRACT: PhasePlan(
                PickAndPlacePhase.DONE, q_place, q_retract, g_open, g_open, 260
            ),
        }
        self._hold_q = q_retract
        self._hold_grip = g_open
        self._step_in_phase = 0
        self._phase = PickAndPlacePhase.APPROACH_PICK

    def next_targets(self) -> tuple[tuple[float, ...], tuple[float, float]]:
        """Advance trajectory by one 500 Hz physics tick and return (arm_q, gripper_q)."""
        if not self.is_busy:
            return tuple(float(v) for v in self._hold_q), (self._hold_grip, self._hold_grip)

        plan = self._plans[self._phase]
        self._step_in_phase += 1
        q_cmd = np.asarray(
            interpolate_min_jerk(
                plan.q_start, plan.q_end, self._step_in_phase, plan.duration_steps
            ),
            dtype=np.float64,
        )
        grip_cmd = float(
            interpolate_min_jerk(
                plan.grip_start, plan.grip_end, self._step_in_phase, plan.duration_steps
            )
        )
        if self._step_in_phase >= plan.duration_steps:
            self._phase = plan.next_phase
            self._step_in_phase = 0
        return tuple(float(v) for v in q_cmd), (grip_cmd, grip_cmd)

    def apply_to_data(self, data: mujoco.MjData) -> PickAndPlacePhase:
        arm_q, grip_q = self.next_targets()
        for name, val in zip(ARM_JOINT_NAMES, arm_q, strict=True):
            data.actuator(name).ctrl[0] = val
        for name, val in zip(GRIPPER_JOINT_NAMES, grip_q, strict=True):
            data.actuator(name).ctrl[0] = val
        return self._phase
