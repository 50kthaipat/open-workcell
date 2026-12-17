from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
GRIPPER_JOINT_NAMES: tuple[str, ...] = ("finger_left", "finger_right")
ALL_ACTUATOR_NAMES: tuple[str, ...] = (*ARM_JOINT_NAMES, *GRIPPER_JOINT_NAMES)

EE_SITE_NAME = "ee_site"
CONVEYOR_PICK_SITE_NAME = "conveyor_pick_site"
GOOD_BIN_SITE_NAME = "good_bin_site"
REJECT_BIN_SITE_NAME = "reject_bin_site"

WORKPIECE_BODY_NAME = "workpiece_0"
WORKPIECE_JOINT_NAME = "workpiece_0_free"
GOOD_BIN_BODY_NAME = "good_bin"
REJECT_BIN_BODY_NAME = "reject_bin"
OVERHEAD_CAM_NAME = "overhead_cam"


@dataclass(frozen=True)
class WorkcellConfig:
    """Physical dimensions, spawn coordinates, and tuning parameters in SI units."""

    timestep: float = 0.002
    workpiece_half_size: tuple[float, float, float] = (0.025, 0.025, 0.025)
    workpiece_mass: float = 0.15
    conveyor_top_z: float = 0.30
    conveyor_pick_xy: tuple[float, float] = (0.45, 0.0)
    good_bin_xy: tuple[float, float] = (0.0, 0.45)
    reject_bin_xy: tuple[float, float] = (0.0, -0.45)
    bin_floor_z: float = 0.15
    bin_inner_half_xy: float = 0.125
    bin_wall_thickness: float = 0.015
    bin_wall_height: float = 0.10
    gripper_open_pos: float = 0.035
    gripper_closed_pos: float = 0.005
    # Elbow-up pose pointing straight down (-Z) behind the camera inspection line of sight.
    home_qpos: tuple[float, ...] = (0.0, -0.35, 1.85, np.pi - 1.50, 0.0, 0.0)


def _add_box_visual_and_collision(
    body: mujoco.MjsBody,
    name_prefix: str,
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
    *,
    pos: list[float],
    size: list[float],
    visual_rgba: list[float],
    collision_rgba: list[float],
    mass: float | None = None,
    condim: int | None = None,
    friction: list[float] | None = None,
) -> None:
    body.add_geom(
        visual_class,
        name=f"{name_prefix}_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=visual_rgba,
    )
    col_kwargs: dict[str, object] = {
        "name": f"{name_prefix}_col",
        "type": mujoco.mjtGeom.mjGEOM_BOX,
        "pos": pos,
        "size": size,
        "rgba": collision_rgba,
    }
    if mass is not None:
        col_kwargs["mass"] = mass
    if condim is not None:
        col_kwargs["condim"] = condim
    if friction is not None:
        col_kwargs["friction"] = friction
    body.add_geom(collision_class, **col_kwargs)


def _add_capsule_link(
    body: mujoco.MjsBody,
    name_prefix: str,
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
    *,
    fromto: list[float],
    radius: float,
    mass: float,
    visual_rgba: list[float],
) -> None:
    body.add_geom(
        visual_class,
        name=f"{name_prefix}_visual",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=fromto,
        size=[radius],
        rgba=visual_rgba,
    )
    body.add_geom(
        collision_class,
        name=f"{name_prefix}_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=fromto,
        size=[radius],
        mass=mass,
        rgba=[0.20, 0.75, 0.35, 0.45],
    )


def _add_bin(
    spec: mujoco.MjSpec,
    name: str,
    site_name: str,
    xy: tuple[float, float],
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
    config: WorkcellConfig,
    color_rgba: list[float],
) -> None:
    inner = config.bin_inner_half_xy
    wall_t = config.bin_wall_thickness
    outer = inner + wall_t
    floor_half_z = config.bin_floor_z * 0.5
    wall_half_z = config.bin_wall_height * 0.5
    wall_center_z = config.bin_floor_z + wall_half_z
    wall_center_offset = inner + wall_t * 0.5

    bin_body = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], 0.0])
    wall_col_rgba = [0.25, 0.55, 0.90, 0.45]

    _add_box_visual_and_collision(
        bin_body,
        f"{name}_bottom",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, floor_half_z],
        size=[outer, outer, floor_half_z],
        visual_rgba=color_rgba,
        collision_rgba=[0.20, 0.75, 0.35, 0.45],
    )
    _add_box_visual_and_collision(
        bin_body,
        f"{name}_wall_front",
        visual_class,
        collision_class,
        pos=[wall_center_offset, 0.0, wall_center_z],
        size=[wall_t * 0.5, outer, wall_half_z],
        visual_rgba=color_rgba,
        collision_rgba=wall_col_rgba,
    )
    _add_box_visual_and_collision(
        bin_body,
        f"{name}_wall_back",
        visual_class,
        collision_class,
        pos=[-wall_center_offset, 0.0, wall_center_z],
        size=[wall_t * 0.5, outer, wall_half_z],
        visual_rgba=color_rgba,
        collision_rgba=wall_col_rgba,
    )
    _add_box_visual_and_collision(
        bin_body,
        f"{name}_wall_left",
        visual_class,
        collision_class,
        pos=[0.0, wall_center_offset, wall_center_z],
        size=[inner, wall_t * 0.5, wall_half_z],
        visual_rgba=color_rgba,
        collision_rgba=wall_col_rgba,
    )
    _add_box_visual_and_collision(
        bin_body,
        f"{name}_wall_right",
        visual_class,
        collision_class,
        pos=[0.0, -wall_center_offset, wall_center_z],
        size=[inner, wall_t * 0.5, wall_half_z],
        visual_rgba=color_rgba,
        collision_rgba=wall_col_rgba,
    )

    place_z = config.bin_floor_z + config.workpiece_half_size[2] + 0.015
    bin_body.add_site(
        name=site_name,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, place_z],
        size=[0.025, 0.025, 0.015],
        rgba=[0.15, 0.80, 0.85, 0.35],
    )


def _add_position_servo(
    spec: mujoco.MjSpec,
    name: str,
    *,
    kp: float,
    ctrlrange: list[float],
    forcerange: list[float],
) -> None:
    servo = spec.add_actuator(
        name=name,
        target=name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    servo.set_to_position(kp=kp, dampratio=1.0)
    servo.ctrllimited = True
    servo.ctrlrange = ctrlrange
    servo.forcelimited = True
    servo.forcerange = forcerange


def build_workcell_spec(config: WorkcellConfig | None = None) -> mujoco.MjSpec:
    """Build the 6-DoF industrial pick-and-place workcell procedurally using MjSpec."""
    cfg = config or WorkcellConfig()
    spec = mujoco.MjSpec()
    spec.modelname = "open_workcell"
    spec.compiler.degree = False

    spec.option.timestep = cfg.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.solmix = mujoco.mjtSolMix.mjSOLMIX_SERIES
    spec.option.impratio = 10.0
    spec.option.fricmix = mujoco.mjtFricMix.mjFRICMIX_GEOMETRIC

    spec.default.geom.solref = [0.005, 1.0]
    spec.default.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    visual_class = spec.add_default("visual", spec.default)
    visual_class.geom.group = 2
    visual_class.geom.contype = 0
    visual_class.geom.conaffinity = 0
    visual_class.geom.density = 0.0
    visual_class.geom.mass = 0.0

    collision_class = spec.add_default("collision", spec.default)
    collision_class.geom.group = 3
    collision_class.geom.contype = 1
    collision_class.geom.conaffinity = 1
    collision_class.geom.condim = 4
    collision_class.geom.friction = [0.8, 0.02, 0.001]
    collision_class.geom.solref = [0.005, 1.0]
    collision_class.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # Floor & studio lighting
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        group=0,
        rgba=[0.24, 0.26, 0.29, 1.0],
        condim=4,
        friction=[0.8, 0.02, 0.001],
    )
    spec.worldbody.add_light(pos=[0.5, 0.0, 2.2], dir=[0.0, 0.0, -1.0], diffuse=[0.85, 0.85, 0.85])

    # Overhead AOI camera centered above the conveyor inspection/pick zone
    spec.worldbody.add_camera(
        name=OVERHEAD_CAM_NAME,
        pos=[cfg.conveyor_pick_xy[0], cfg.conveyor_pick_xy[1], 1.15],
        xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        fovy=45.0,
    )

    # Robot pedestal + 6-DoF articulated manipulator + 2-finger parallel gripper
    pedestal = spec.worldbody.add_body(name="robot_pedestal", pos=[0.0, 0.0, 0.0])
    pedestal.add_geom(
        visual_class,
        name="pedestal_visual",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.15],
        size=[0.10, 0.15],
        rgba=[0.22, 0.25, 0.30, 1.0],
    )
    pedestal.add_geom(
        collision_class,
        name="pedestal_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.15],
        size=[0.10, 0.15],
        rgba=[0.20, 0.75, 0.35, 0.45],
    )

    pan_range = [-np.pi, np.pi]
    lift_range = [-2.4, 2.4]
    elbow_range = [0.15, 2.75]
    wrist1_range = [-2.8, 2.8]
    wrist2_range = [-1.5, 1.5]
    wrist3_range = [-np.pi, np.pi]

    pan_body = pedestal.add_body(name="shoulder_pan_link", pos=[0.0, 0.0, 0.30])
    pan_body.add_joint(
        name="shoulder_pan",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=pan_range,
        armature=0.10,
        damping=[4.0, 0.0, 0.0],
    )
    _add_capsule_link(
        pan_body,
        "shoulder_pan",
        visual_class,
        collision_class,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.08],
        radius=0.065,
        mass=2.2,
        visual_rgba=[0.88, 0.45, 0.14, 1.0],
    )

    lift_body = pan_body.add_body(name="upper_arm_link", pos=[0.0, 0.0, 0.08])
    lift_body.add_joint(
        name="shoulder_lift",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        range=lift_range,
        armature=0.10,
        damping=[4.0, 0.0, 0.0],
    )
    _add_capsule_link(
        lift_body,
        "upper_arm",
        visual_class,
        collision_class,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.42],
        radius=0.050,
        mass=2.8,
        visual_rgba=[0.82, 0.85, 0.88, 1.0],
    )

    elbow_body = lift_body.add_body(name="forearm_link", pos=[0.0, 0.0, 0.42])
    elbow_body.add_joint(
        name="elbow",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        range=elbow_range,
        armature=0.08,
        damping=[3.0, 0.0, 0.0],
    )
    _add_capsule_link(
        elbow_body,
        "forearm",
        visual_class,
        collision_class,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.38],
        radius=0.042,
        mass=1.9,
        visual_rgba=[0.88, 0.45, 0.14, 1.0],
    )

    wrist1_body = elbow_body.add_body(name="wrist_1_link", pos=[0.0, 0.0, 0.38])
    wrist1_body.add_joint(
        name="wrist_1",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        range=wrist1_range,
        armature=0.04,
        damping=[1.5, 0.0, 0.0],
    )
    _add_capsule_link(
        wrist1_body,
        "wrist_1",
        visual_class,
        collision_class,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.06],
        radius=0.036,
        mass=0.8,
        visual_rgba=[0.30, 0.33, 0.38, 1.0],
    )

    wrist2_body = wrist1_body.add_body(name="wrist_2_link", pos=[0.0, 0.0, 0.06])
    wrist2_body.add_joint(
        name="wrist_2",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1.0, 0.0, 0.0],
        range=wrist2_range,
        armature=0.04,
        damping=[1.5, 0.0, 0.0],
    )
    _add_capsule_link(
        wrist2_body,
        "wrist_2",
        visual_class,
        collision_class,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.05],
        radius=0.032,
        mass=0.6,
        visual_rgba=[0.82, 0.85, 0.88, 1.0],
    )

    wrist3_body = wrist2_body.add_body(name="wrist_3_link", pos=[0.0, 0.0, 0.05])
    wrist3_body.add_joint(
        name="wrist_3",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=wrist3_range,
        armature=0.02,
        damping=[0.8, 0.0, 0.0],
    )
    _add_capsule_link(
        wrist3_body,
        "wrist_3",
        visual_class,
        collision_class,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.045],
        radius=0.028,
        mass=0.45,
        visual_rgba=[0.25, 0.28, 0.32, 1.0],
    )

    # Parallel gripper palm + ee_site + two opposing slide fingers
    _add_box_visual_and_collision(
        wrist3_body,
        "gripper_palm",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, 0.062],
        size=[0.022, 0.055, 0.014],
        mass=0.30,
        visual_rgba=[0.18, 0.20, 0.24, 1.0],
        collision_rgba=[0.95, 0.55, 0.15, 0.45],
    )
    wrist3_body.add_site(
        name=EE_SITE_NAME,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.125],
        size=[0.012],
        rgba=[0.95, 0.25, 0.25, 0.45],
    )

    finger_specs = (
        ("finger_left", [0.0, 0.010, 0.076], [0.0, 1.0, 0.0]),
        ("finger_right", [0.0, -0.010, 0.076], [0.0, -1.0, 0.0]),
    )
    for finger_name, f_pos, f_axis in finger_specs:
        f_body = wrist3_body.add_body(name=f"{finger_name}_link", pos=f_pos)
        f_body.add_joint(
            name=finger_name,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=f_axis,
            range=[0.0, 0.038],
            armature=0.01,
            damping=[2.0, 0.0, 0.0],
        )
        _add_box_visual_and_collision(
            f_body,
            finger_name,
            visual_class,
            collision_class,
            pos=[0.0, 0.0, 0.034],
            size=[0.018, 0.008, 0.034],
            mass=0.08,
            condim=4,
            friction=[1.2, 0.02, 0.001],
            visual_rgba=[0.85, 0.72, 0.15, 1.0],
            collision_rgba=[0.90, 0.80, 0.15, 0.55],
        )

    # Position servos for all 6 arm joints and 2 gripper fingers
    arm_servo_configs = (
        ("shoulder_pan", 3000.0, pan_range, [-180.0, 180.0]),
        ("shoulder_lift", 6000.0, lift_range, [-240.0, 240.0]),
        ("elbow", 5000.0, elbow_range, [-200.0, 200.0]),
        ("wrist_1", 1800.0, wrist1_range, [-90.0, 90.0]),
        ("wrist_2", 1800.0, wrist2_range, [-90.0, 90.0]),
        ("wrist_3", 1000.0, wrist3_range, [-60.0, 60.0]),
    )
    for j_name, kp, j_range, f_range in arm_servo_configs:
        _add_position_servo(spec, j_name, kp=kp, ctrlrange=j_range, forcerange=f_range)

    for finger_name in GRIPPER_JOINT_NAMES:
        _add_position_servo(
            spec,
            finger_name,
            kp=600.0,
            ctrlrange=[0.0, 0.038],
            forcerange=[-60.0, 60.0],
        )

    # Conveyor table + pick site
    conveyor_half_z = cfg.conveyor_top_z * 0.5
    conveyor = spec.worldbody.add_body(
        name="conveyor_table",
        pos=[cfg.conveyor_pick_xy[0] + 0.05, cfg.conveyor_pick_xy[1], 0.0],
    )
    _add_box_visual_and_collision(
        conveyor,
        "conveyor_bed",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, conveyor_half_z],
        size=[0.22, 0.45, conveyor_half_z],
        condim=4,
        friction=[0.8, 0.02, 0.001],
        visual_rgba=[0.16, 0.22, 0.28, 1.0],
        collision_rgba=[0.20, 0.75, 0.35, 0.45],
    )
    spec.worldbody.add_site(
        name=CONVEYOR_PICK_SITE_NAME,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[
            cfg.conveyor_pick_xy[0],
            cfg.conveyor_pick_xy[1],
            cfg.conveyor_top_z + cfg.workpiece_half_size[2],
        ],
        size=list(cfg.workpiece_half_size),
        rgba=[0.15, 0.80, 0.85, 0.35],
    )

    # Sorting bins (good_bin & reject_bin)
    _add_bin(
        spec,
        GOOD_BIN_BODY_NAME,
        GOOD_BIN_SITE_NAME,
        cfg.good_bin_xy,
        visual_class,
        collision_class,
        cfg,
        color_rgba=[0.18, 0.62, 0.34, 1.0],
    )
    _add_bin(
        spec,
        REJECT_BIN_BODY_NAME,
        REJECT_BIN_SITE_NAME,
        cfg.reject_bin_xy,
        visual_class,
        collision_class,
        cfg,
        color_rgba=[0.74, 0.22, 0.22, 1.0],
    )

    # Workpiece with freejoint spawned 1 mm above conveyor surface to avoid initial penetration
    wp_spawn_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
    workpiece = spec.worldbody.add_body(
        name=WORKPIECE_BODY_NAME,
        pos=[cfg.conveyor_pick_xy[0], cfg.conveyor_pick_xy[1], wp_spawn_z],
    )
    workpiece.add_joint(name=WORKPIECE_JOINT_NAME, type=mujoco.mjtJoint.mjJNT_FREE)
    _add_box_visual_and_collision(
        workpiece,
        WORKPIECE_BODY_NAME,
        visual_class,
        collision_class,
        pos=[0.0, 0.0, 0.0],
        size=list(cfg.workpiece_half_size),
        mass=cfg.workpiece_mass,
        condim=4,
        friction=[0.9, 0.02, 0.001],
        visual_rgba=[0.92, 0.82, 0.24, 1.0],
        collision_rgba=[0.20, 0.75, 0.35, 0.50],
    )

    # Exclude self-collision between adjacent kinematic parent/child bodies
    adjacent_pairs = (
        ("robot_pedestal", "shoulder_pan_link"),
        ("shoulder_pan_link", "upper_arm_link"),
        ("upper_arm_link", "forearm_link"),
        ("forearm_link", "wrist_1_link"),
        ("wrist_1_link", "wrist_2_link"),
        ("wrist_2_link", "wrist_3_link"),
        ("forearm_link", "wrist_2_link"),
        ("wrist_1_link", "wrist_3_link"),
        ("wrist_3_link", "finger_left_link"),
        ("wrist_3_link", "finger_right_link"),
    )
    for b1, b2 in adjacent_pairs:
        spec.add_exclude(bodyname1=b1, bodyname2=b2)

    # Keyframe 'home' matches exact kinematic tree order: 6 arm + 2 fingers + 7 workpiece
    home_qpos = [
        *cfg.home_qpos,
        cfg.gripper_open_pos,
        cfg.gripper_open_pos,
        cfg.conveyor_pick_xy[0],
        cfg.conveyor_pick_xy[1],
        wp_spawn_z,
        1.0,
        0.0,
        0.0,
        0.0,
    ]
    home_ctrl = [*cfg.home_qpos, cfg.gripper_open_pos, cfg.gripper_open_pos]
    spec.add_key(name="home", qpos=home_qpos, ctrl=home_ctrl)

    return spec


def reset_workcell_to_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: WorkcellConfig | None = None,
) -> None:
    """Reset robot arm, open gripper, and place workpiece_0 at conveyor pick spawn."""
    cfg = config or WorkcellConfig()
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    for joint_name, val in zip(ARM_JOINT_NAMES, cfg.home_qpos, strict=True):
        data.joint(joint_name).qpos[0] = val
        data.actuator(joint_name).ctrl[0] = val
    for finger_name in GRIPPER_JOINT_NAMES:
        data.joint(finger_name).qpos[0] = cfg.gripper_open_pos
        data.actuator(finger_name).ctrl[0] = cfg.gripper_open_pos
    mujoco.mj_forward(model, data)


def compile_workcell(
    config: WorkcellConfig | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build and compile the workcell MjSpec, initialized at the home keyframe."""
    cfg = config or WorkcellConfig()
    spec = build_workcell_spec(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_workcell_to_home(model, data, cfg)
    return model, data


def is_position_in_bin(
    pos: np.ndarray,
    bin_xy: tuple[float, float],
    config: WorkcellConfig | None = None,
) -> bool:
    """Return True if a 3D workpiece center sits inside the bin cavity bounds."""
    cfg = config or WorkcellConfig()
    margin = cfg.bin_inner_half_xy - cfg.workpiece_half_size[0] * 0.5
    in_x = abs(float(pos[0]) - bin_xy[0]) <= margin
    in_y = abs(float(pos[1]) - bin_xy[1]) <= margin
    min_z = cfg.bin_floor_z
    max_z = cfg.bin_floor_z + cfg.bin_wall_height
    in_z = min_z <= float(pos[2]) <= max_z
    return in_x and in_y and in_z
