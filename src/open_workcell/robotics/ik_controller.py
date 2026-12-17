from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np

from open_workcell.core.models import InspectionVerdict
from open_workcell.robotics.workcell_spec import (
    ARM_JOINT_NAMES,
    CONVEYOR_PICK_SITE_NAME,
    EE_SITE_NAME,
    GOOD_BIN_SITE_NAME,
    GRIPPER_JOINT_NAMES,
    REJECT_BIN_SITE_NAME,
    WORKPIECE_BODY_NAME,
    WorkcellConfig,
)

TOP_DOWN_ROTATION: np.ndarray = np.diag([-1.0, 1.0, -1.0])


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
    max_step_rad: float = 0.25
    rot_weight: float = 0.5
    pos_tol_m: float = 1e-4
    rot_tol_rad: float = 1e-3
    max_iterations: int = 250


@dataclass(frozen=True)
class IKResult:
    qpos: np.ndarray
    converged: bool
    pos_err_m: float
    rot_err_rad: float
    iterations: int


@dataclass(frozen=True)
class PhasePlan:
    next_phase: PickAndPlacePhase
    q_start: np.ndarray
    q_end: np.ndarray
    grip_start: float
    grip_end: float
    duration_steps: int


def resolve_bin_site(verdict: InspectionVerdict) -> str:
    """Map an inspection verdict to its destination bin site name."""
    if verdict == InspectionVerdict.PASS:
        return GOOD_BIN_SITE_NAME
    if verdict.value.startswith("REJECT_"):
        return REJECT_BIN_SITE_NAME
    raise ValueError(f"Unsupported verdict for pick-and-place routing: {verdict}")


def interpolate_min_jerk(
    start: np.ndarray | float,
    end: np.ndarray | float,
    step_idx: int,
    total_steps: int,
) -> np.ndarray | float:
    """Evaluate a 5th-order minimum-jerk trajectory at step_idx in [0, total_steps]."""
    if total_steps <= 0:
        return end
    tau = float(np.clip(step_idx / total_steps, 0.0, 1.0))
    scale = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return start + scale * (end - start)


class DampedLeastSquaresIK:
    """Damped least-squares Jacobian IK solver using mujoco.mj_jacSite."""

    def __init__(self, model: mujoco.MjModel, config: IKConfig | None = None) -> None:
        self._model = model
        self._config = config or IKConfig()
        self._site_id = int(model.site(self._config.site_name).id)
        self._dof_indices = [
            int(model.joint(name).dofadr[0]) for name in self._config.joint_names
        ]
        self._q_min = np.array(
            [float(model.joint(name).range[0]) for name in self._config.joint_names],
            dtype=np.float64,
        )
        self._q_max = np.array(
            [float(model.joint(name).range[1]) for name in self._config.joint_names],
            dtype=np.float64,
        )
        # Isolated scratch MjData keeps IK evaluation side-effect free on live simulation state.
        self._scratch = mujoco.MjData(model)

    def _evaluate_site(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for name, val in zip(self._config.joint_names, q, strict=True):
            self._scratch.joint(name).qpos[0] = float(val)
        mujoco.mj_fwdPosition(self._model, self._scratch)
        site_view = self._scratch.site(self._config.site_name)
        return site_view.xpos.copy(), site_view.xmat.copy()

    def solve(
        self,
        target_pos: np.ndarray,
        target_mat: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        cfg = self._config
        tgt_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)

        if q_init is None:
            q_seed = 0.5 * (self._q_min + self._q_max)
        else:
            q_seed = np.asarray(q_init, dtype=np.float64).reshape(len(cfg.joint_names)).copy()
            # Align base pan and wrist roll toward target azimuth across quadrants.
            r_xy = float(np.hypot(tgt_pos[0], tgt_pos[1]))
            if r_xy > 0.08:
                desired_pan = float(np.arctan2(tgt_pos[1], tgt_pos[0]))
                delta_pan = desired_pan - q_seed[0]
                q_seed[0] = desired_pan
                if target_mat is not None and len(q_seed) >= 6:
                    wrapped = (q_seed[5] + delta_pan + np.pi) % (2.0 * np.pi) - np.pi
                    q_seed[5] = float(np.clip(wrapped, self._q_min[5], self._q_max[5]))
        q = np.clip(q_seed.copy(), self._q_min, self._q_max)

        jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        jacr = np.zeros((3, self._model.nv), dtype=np.float64)
        cur_mat_3 = np.zeros((3, 3), dtype=np.float64)
        err_quat = np.zeros(4, dtype=np.float64)
        err_rot = np.zeros(3, dtype=np.float64)

        pos_err = float("inf")
        rot_err = 0.0
        converged = False
        iters = 0

        tgt_mat_3 = (
            np.asarray(target_mat, dtype=np.float64).reshape(3, 3)
            if target_mat is not None
            else None
        )

        for iteration in range(1, cfg.max_iterations + 1):
            iters = iteration
            cur_pos, cur_mat = self._evaluate_site(q)
            err_pos = tgt_pos - cur_pos
            pos_err = float(np.linalg.norm(err_pos))

            mujoco.mj_jacSite(self._model, self._scratch, jacp, jacr, self._site_id)
            j_pos = jacp[:, self._dof_indices]

            if tgt_mat_3 is not None:
                cur_mat_3[:] = cur_mat.reshape(3, 3)
                # R_err = R_target @ R_current^T gives world-frame axis-angle error.
                r_err = tgt_mat_3 @ cur_mat_3.T
                mujoco.mju_mat2Quat(err_quat, r_err.reshape(9))
                mujoco.mju_quat2Vel(err_rot, err_quat, 1.0)
                rot_err = float(np.linalg.norm(err_rot))
                if pos_err <= cfg.pos_tol_m and rot_err <= cfg.rot_tol_rad:
                    converged = True
                    break
                j_rot = jacr[:, self._dof_indices]
                jac = np.vstack([j_pos, cfg.rot_weight * j_rot])
                err = np.concatenate([err_pos, cfg.rot_weight * err_rot])
            else:
                if pos_err <= cfg.pos_tol_m:
                    converged = True
                    break
                jac = j_pos
                err = err_pos

            reg = (cfg.damping**2) * np.eye(jac.shape[0], dtype=np.float64)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + reg, err)

            if tgt_mat_3 is None:
                j_pinv = jac.T @ np.linalg.inv(jac @ jac.T + reg)
                nullspace = np.eye(len(q), dtype=np.float64) - j_pinv @ jac
                dq = dq + 0.05 * (nullspace @ (q_seed - q))

            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > cfg.max_step_rad:
                dq = dq * (cfg.max_step_rad / dq_norm)

            q = np.clip(q + cfg.step_scale * dq, self._q_min, self._q_max)

        cur_pos, cur_mat = self._evaluate_site(q)
        pos_err = float(np.linalg.norm(tgt_pos - cur_pos))
        if tgt_mat_3 is not None:
            cur_mat_3[:] = cur_mat.reshape(3, 3)
            r_err = tgt_mat_3 @ cur_mat_3.T
            mujoco.mju_mat2Quat(err_quat, r_err.reshape(9))
            mujoco.mju_quat2Vel(err_rot, err_quat, 1.0)
            rot_err = float(np.linalg.norm(err_rot))
            converged = pos_err <= cfg.pos_tol_m and rot_err <= cfg.rot_tol_rad
        else:
            converged = pos_err <= cfg.pos_tol_m

        return IKResult(
            qpos=q,
            converged=converged,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            iterations=iters,
        )


class PickAndPlaceController:
    """Phase-driven 6-DoF pick-and-place controller with verdict-based bin routing."""

    def __init__(
        self,
        model: mujoco.MjModel,
        workcell_config: WorkcellConfig | None = None,
        ik_solver: DampedLeastSquaresIK | None = None,
    ) -> None:
        self._model = model
        self._wc_cfg = workcell_config or WorkcellConfig()
        self._ik = ik_solver or DampedLeastSquaresIK(model)
        self._phase = PickAndPlacePhase.IDLE
        self._phase_history: list[PickAndPlacePhase] = [PickAndPlacePhase.IDLE]
        self._plans: dict[PickAndPlacePhase, PhasePlan] = {}
        self._step_in_phase = 0
        self._hold_q = np.array(self._wc_cfg.home_qpos, dtype=np.float64)
        self._hold_grip = self._wc_cfg.gripper_open_pos
        self._target_bin_site: str | None = None

    @property
    def phase(self) -> PickAndPlacePhase:
        return self._phase

    @property
    def phase_history(self) -> list[PickAndPlacePhase]:
        return list(self._phase_history)

    @property
    def target_bin_site(self) -> str | None:
        return self._target_bin_site

    def _read_arm_qpos(self, data: mujoco.MjData) -> np.ndarray:
        return np.array(
            [float(data.joint(name).qpos[0]) for name in ARM_JOINT_NAMES],
            dtype=np.float64,
        )

    def _write_controls(self, data: mujoco.MjData, q_arm: np.ndarray, grip: float) -> None:
        for name, val in zip(ARM_JOINT_NAMES, q_arm, strict=True):
            data.actuator(name).ctrl[0] = float(val)
        for name in GRIPPER_JOINT_NAMES:
            data.actuator(name).ctrl[0] = float(grip)

    def _solve_waypoint(self, pos: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
        res = self._ik.solve(pos, target_mat=TOP_DOWN_ROTATION, q_init=q_seed)
        if res.pos_err_m > 0.005:
            raise RuntimeError(
                f"IK failed to reach waypoint {pos.tolist()}: pos_err={res.pos_err_m:.4f} m"
            )
        return res.qpos

    def start(
        self,
        data: mujoco.MjData,
        verdict: InspectionVerdict,
        *,
        pick_site: str = CONVEYOR_PICK_SITE_NAME,
        track_workpiece: bool = True,
    ) -> None:
        """Plan waypoints from live scene state and begin APPROACH_PICK."""
        bin_site = resolve_bin_site(verdict)
        self._target_bin_site = bin_site

        pick_pos = data.site(pick_site).xpos.copy()
        if track_workpiece:
            wp_pos = data.body(WORKPIECE_BODY_NAME).xpos.copy()
            pick_pos[0] = wp_pos[0]
            pick_pos[1] = wp_pos[1]

        bin_pos = data.site(bin_site).xpos.copy()

        q_start = self._read_arm_qpos(data)
        q_approach_pick = self._solve_waypoint(pick_pos + np.array([0.0, 0.0, 0.14]), q_start)
        q_descend_pick = self._solve_waypoint(pick_pos, q_approach_pick)
        q_lift = self._solve_waypoint(pick_pos + np.array([0.0, 0.0, 0.20]), q_descend_pick)
        q_transit_place = self._solve_waypoint(bin_pos + np.array([0.0, 0.0, 0.26]), q_lift)
        q_descend_place = self._solve_waypoint(bin_pos, q_transit_place)
        q_retract = q_transit_place.copy()

        g_open = self._wc_cfg.gripper_open_pos
        g_closed = self._wc_cfg.gripper_closed_pos

        self._plans = {
            PickAndPlacePhase.APPROACH_PICK: PhasePlan(
                next_phase=PickAndPlacePhase.DESCEND_PICK,
                q_start=q_start,
                q_end=q_approach_pick,
                grip_start=g_open,
                grip_end=g_open,
                duration_steps=300,
            ),
            PickAndPlacePhase.DESCEND_PICK: PhasePlan(
                next_phase=PickAndPlacePhase.CLOSE_GRIP,
                q_start=q_approach_pick,
                q_end=q_descend_pick,
                grip_start=g_open,
                grip_end=g_open,
                duration_steps=250,
            ),
            PickAndPlacePhase.CLOSE_GRIP: PhasePlan(
                next_phase=PickAndPlacePhase.LIFT,
                q_start=q_descend_pick,
                q_end=q_descend_pick,
                grip_start=g_open,
                grip_end=g_closed,
                duration_steps=225,
            ),
            PickAndPlacePhase.LIFT: PhasePlan(
                next_phase=PickAndPlacePhase.TRANSIT_PLACE,
                q_start=q_descend_pick,
                q_end=q_lift,
                grip_start=g_closed,
                grip_end=g_closed,
                duration_steps=300,
            ),
            PickAndPlacePhase.TRANSIT_PLACE: PhasePlan(
                next_phase=PickAndPlacePhase.DESCEND_PLACE,
                q_start=q_lift,
                q_end=q_transit_place,
                grip_start=g_closed,
                grip_end=g_closed,
                duration_steps=400,
            ),
            PickAndPlacePhase.DESCEND_PLACE: PhasePlan(
                next_phase=PickAndPlacePhase.OPEN_GRIP,
                q_start=q_transit_place,
                q_end=q_descend_place,
                grip_start=g_closed,
                grip_end=g_closed,
                duration_steps=300,
            ),
            PickAndPlacePhase.OPEN_GRIP: PhasePlan(
                next_phase=PickAndPlacePhase.RETRACT,
                q_start=q_descend_place,
                q_end=q_descend_place,
                grip_start=g_closed,
                grip_end=g_open,
                duration_steps=225,
            ),
            PickAndPlacePhase.RETRACT: PhasePlan(
                next_phase=PickAndPlacePhase.DONE,
                q_start=q_descend_place,
                q_end=q_retract,
                grip_start=g_open,
                grip_end=g_open,
                duration_steps=250,
            ),
        }

        self._hold_q = q_retract
        self._hold_grip = g_open
        self._step_in_phase = 0
        self._phase = PickAndPlacePhase.APPROACH_PICK
        self._phase_history = [PickAndPlacePhase.IDLE, PickAndPlacePhase.APPROACH_PICK]

    def update(self, data: mujoco.MjData) -> PickAndPlacePhase:
        """Apply actuator commands for the current phase and advance transitions."""
        if self._phase in (PickAndPlacePhase.IDLE, PickAndPlacePhase.DONE):
            self._write_controls(data, self._hold_q, self._hold_grip)
            return self._phase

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
        self._write_controls(data, q_cmd, grip_cmd)

        if self._step_in_phase >= plan.duration_steps:
            self._phase = plan.next_phase
            self._phase_history.append(self._phase)
            self._step_in_phase = 0

        return self._phase

    def run_step(self, data: mujoco.MjData) -> PickAndPlacePhase:
        """Compute control command and step the MuJoCo simulation forward once."""
        phase = self.update(data)
        mujoco.mj_step(self._model, data)
        return phase

    def run_cycle(
        self,
        data: mujoco.MjData,
        verdict: InspectionVerdict,
        *,
        settle_steps: int = 250,
        max_steps: int = 5000,
    ) -> PickAndPlacePhase:
        """Execute a full pick-and-place cycle until DONE plus post-release settle."""
        self.start(data, verdict)
        for _ in range(max_steps):
            if self.run_step(data) == PickAndPlacePhase.DONE:
                break
        else:
            raise TimeoutError(
                f"PickAndPlaceController did not reach DONE within {max_steps} steps "
                f"(stuck in {self._phase})"
            )

        for _ in range(settle_steps):
            self.run_step(data)
        return self._phase
