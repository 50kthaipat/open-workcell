from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

CONVEYOR_DRIVE_JOINT = "conveyor_drive_shaft"
CONVEYOR_DRIVE_ACTUATOR = "conveyor_motor"
REJECT_PUSHER_JOINT = "reject_pusher_slide"
REJECT_PUSHER_ACTUATOR = "reject_pusher"
JAM_SHOE_JOINT = "jam_shoe_slide"
JAM_SHOE_ACTUATOR = "jam_shoe"

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
GRIPPER_JOINT_NAMES: tuple[str, ...] = ("finger_left", "finger_right")
ALL_ACTUATOR_NAMES: tuple[str, ...] = (
    CONVEYOR_DRIVE_ACTUATOR,
    REJECT_PUSHER_ACTUATOR,
    JAM_SHOE_ACTUATOR,
    *ARM_JOINT_NAMES,
    *GRIPPER_JOINT_NAMES,
)

PHOTOEYE_SENSOR_NAMES: tuple[str, ...] = (
    "pe_infeed",
    "pe_aoi",
    "pe_reject",
    "pe_pick",
)

EE_SITE_NAME = "ee_site"
CONVEYOR_PICK_SITE_NAME = "conveyor_pick_site"
GOOD_BIN_SITE_NAME = "good_bin_site"
REJECT_BIN_SITE_NAME = "reject_bin_site"
GOOD_BIN_BODY_NAME = "good_bin"
REJECT_BIN_BODY_NAME = "reject_bin"
OVERHEAD_CAM_NAME = "overhead_cam"
WORKPIECE_POOL_SIZE = 8
PHOTOEYE_TRIGGER_MAX_M = 0.135


def workpiece_body_name(index: int) -> str:
    return f"workpiece_{index}"


def workpiece_joint_name(index: int) -> str:
    return f"workpiece_{index}_free"


def is_photoeye_triggered(distance_m: float) -> bool:
    """Return True when a rangefinder photoeye detects a workpiece across the belt."""
    return 0.0 < distance_m < PHOTOEYE_TRIGGER_MAX_M


@dataclass(frozen=True)
class WorkcellConfig:
    """SI-unit dimensions and physical tuning for the coupled v2 workcell."""

    timestep: float = 0.002
    conveyor_x: float = 0.50
    conveyor_top_z: float = 0.30
    roller_count: int = 26
    roller_radius: float = 0.017
    roller_pitch: float = 0.036
    roller_half_width: float = 0.075
    workpiece_half_size: tuple[float, float, float] = (0.025, 0.025, 0.025)
    workpiece_mass: float = 0.16
    conveyor_infeed_y: float = -0.39
    conveyor_aoi_y: float = -0.16
    conveyor_reject_y: float = 0.16
    conveyor_pick_y: float = 0.34
    good_bin_xy: tuple[float, float] = (0.0, 0.46)
    reject_bin_xy: tuple[float, float] = (0.27, 0.16)
    bin_floor_z: float = 0.15
    bin_inner_half_xy: float = 0.105
    bin_wall_thickness: float = 0.015
    bin_wall_height: float = 0.095
    gripper_open_pos: float = 0.035
    gripper_closed_pos: float = 0.005
    home_qpos: tuple[float, ...] = (0.0, -0.35, 1.85, math.pi - 1.50, 0.0, 0.0)


@dataclass(frozen=True)
class _GeomClasses:
    visual: mujoco.MjsDefault
    collision: mujoco.MjsDefault


@dataclass(frozen=True)
class _BoxSpec:
    prefix: str
    pos: list[float]
    size: list[float]
    visual_rgba: list[float]
    collision_rgba: list[float]
    mass: float | None = None
    condim: int | None = None
    friction: list[float] | None = None


@dataclass(frozen=True)
class _CapsuleSpec:
    prefix: str
    fromto: list[float]
    radius: float
    mass: float
    visual_rgba: list[float]


@dataclass(frozen=True)
class _BinSpec:
    name: str
    site_name: str
    touch_site_name: str
    xy: tuple[float, float]
    color_rgba: list[float]


def _add_box_pair(body: mujoco.MjsBody, classes: _GeomClasses, box: _BoxSpec) -> None:
    body.add_geom(
        classes.visual,
        name=f"{box.prefix}_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=box.pos,
        size=box.size,
        rgba=box.visual_rgba,
    )
    geom = body.add_geom(
        classes.collision,
        name=f"{box.prefix}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=box.pos,
        size=box.size,
        rgba=box.collision_rgba,
    )
    if box.mass is not None:
        geom.mass = box.mass
    if box.condim is not None:
        geom.condim = box.condim
    if box.friction is not None:
        geom.friction = box.friction


def _add_capsule_link(body: mujoco.MjsBody, classes: _GeomClasses, cap: _CapsuleSpec) -> None:
    body.add_geom(
        classes.visual,
        name=f"{cap.prefix}_visual",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=cap.fromto,
        size=[cap.radius],
        rgba=cap.visual_rgba,
    )
    body.add_geom(
        classes.collision,
        name=f"{cap.prefix}_col",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=cap.fromto,
        size=[cap.radius],
        mass=cap.mass,
        rgba=[0.20, 0.75, 0.35, 0.45],
    )


def _add_position_servo(
    spec: mujoco.MjSpec,
    name: str,
    *,
    target: str | None = None,
    kp: float,
    ctrlrange: list[float],
    forcerange: list[float],
) -> None:
    servo = spec.add_actuator(
        name=name,
        target=target or name,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    servo.set_to_position(kp=kp, dampratio=1.0)
    servo.ctrllimited = True
    servo.ctrlrange = ctrlrange
    servo.forcelimited = True
    servo.forcerange = forcerange


def _add_split_rail(
    conveyor: mujoco.MjsBody,
    classes: _GeomClasses,
    side: str,
    x_pos: float,
    cfg: WorkcellConfig,
) -> None:
    frame_half_len = (cfg.roller_count * cfg.roller_pitch) * 0.5 + 0.03
    cut_lo = cfg.conveyor_reject_y - 0.07
    cut_hi = cfg.conveyor_reject_y + 0.07
    rail_z = cfg.conveyor_top_z + 0.022
    rail_h = 0.022

    up_center = 0.5 * (-frame_half_len + cut_lo)
    up_half = 0.5 * (cut_lo - (-frame_half_len))
    dn_center = 0.5 * (cut_hi + frame_half_len)
    dn_half = 0.5 * (frame_half_len - cut_hi)

    for suffix, y_c, y_h in (("upstream", up_center, up_half), ("downstream", dn_center, dn_half)):
        _add_box_pair(
            conveyor,
            classes,
            _BoxSpec(
                prefix=f"conveyor_rail_{side}_{suffix}",
                pos=[x_pos, y_c, rail_z],
                size=[0.008, y_h, rail_h],
                visual_rgba=[0.30, 0.35, 0.42, 1.0],
                collision_rgba=[0.25, 0.55, 0.90, 0.40],
            ),
        )


def _add_conveyor_rollers(
    spec: mujoco.MjSpec,
    conveyor: mujoco.MjsBody,
    classes: _GeomClasses,
    cfg: WorkcellConfig,
) -> float:
    roller_z = cfg.conveyor_top_z - cfg.roller_radius
    y_start = -0.5 * (cfg.roller_count - 1) * cfg.roller_pitch

    # Axis [-1, 0, 0] ensures positive omega rolls workpieces along +Y.
    for idx in range(cfg.roller_count):
        y_pos = y_start + idx * cfg.roller_pitch
        joint_name = CONVEYOR_DRIVE_JOINT if idx == 0 else f"conveyor_roller_{idx}_joint"
        roller_body = conveyor.add_body(name=f"conveyor_roller_{idx}", pos=[0.0, y_pos, roller_z])
        roller_body.add_joint(
            name=joint_name,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[-1.0, 0.0, 0.0],
            armature=0.04 if idx == 0 else 0.002,
            damping=[0.15 if idx == 0 else 0.005, 0.0, 0.0],
        )
        roller_body.add_geom(
            classes.visual,
            name=f"conveyor_roller_{idx}_visual",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[cfg.roller_radius, cfg.roller_half_width],
            euler=[0.0, math.pi * 0.5, 0.0],
            rgba=[0.52, 0.56, 0.62, 1.0] if idx % 2 == 0 else [0.44, 0.48, 0.54, 1.0],
        )
        roller_body.add_geom(
            classes.collision,
            name=f"conveyor_roller_{idx}_col",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[cfg.roller_radius, cfg.roller_half_width],
            euler=[0.0, math.pi * 0.5, 0.0],
            mass=0.28,
            condim=4,
            friction=[0.95, 0.02, 0.001],
            rgba=[0.20, 0.75, 0.35, 0.42],
        )
        spec.add_exclude(bodyname1="conveyor_assembly", bodyname2=f"conveyor_roller_{idx}")
        if idx > 0:
            eq = spec.add_equality(
                name=f"eq_roller_{idx}",
                type=mujoco.mjtEq.mjEQ_JOINT,
                name1=joint_name,
                name2=CONVEYOR_DRIVE_JOINT,
            )
            eq.data = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    drive_motor = spec.add_actuator(
        name=CONVEYOR_DRIVE_ACTUATOR,
        target=CONVEYOR_DRIVE_JOINT,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    drive_motor.set_to_velocity(kv=15.0)
    drive_motor.ctrllimited = True
    drive_motor.ctrlrange = [0.0, 36.36]
    drive_motor.forcelimited = True
    drive_motor.forcerange = [-45.0, 45.0]
    return y_start


def _add_motor_mount(
    spec: mujoco.MjSpec,
    conveyor: mujoco.MjsBody,
    classes: _GeomClasses,
    cfg: WorkcellConfig,
    y_start: float,
) -> None:
    roller_z = cfg.conveyor_top_z - cfg.roller_radius
    rail_x = cfg.roller_half_width + 0.012
    motor_mount = conveyor.add_body(
        name="conveyor_motor_mount", pos=[rail_x + 0.06, y_start, roller_z]
    )
    motor_mount.add_joint(
        name="motor_mount_vib_y",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 1.0, 0.0],
        armature=0.05,
        stiffness=8000.0,
        damping=[12.0, 0.0, 0.0],
        range=[-0.008, 0.008],
    )
    motor_mount.add_joint(
        name="motor_mount_vib_z",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, 1.0],
        armature=0.05,
        stiffness=8000.0,
        damping=[12.0, 0.0, 0.0],
        range=[-0.008, 0.008],
    )
    _add_box_pair(
        motor_mount,
        classes,
        _BoxSpec(
            prefix="conveyor_motor_housing",
            pos=[0.0, 0.0, 0.0],
            size=[0.045, 0.055, 0.045],
            mass=1.8,
            visual_rgba=[0.16, 0.36, 0.56, 1.0],
            collision_rgba=[0.90, 0.55, 0.15, 0.45],
        ),
    )
    motor_mount.add_site(
        name="motor_mount_accel_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.045],
        size=[0.008],
        rgba=[0.15, 0.80, 0.90, 0.40],
    )

    # Eccentric motor rotor coupled 1:1 to drive shaft so real centripetal forces shake the mount.
    rotor = motor_mount.add_body(name="conveyor_motor_rotor", pos=[0.0, 0.0, 0.0])
    rotor.add_joint(
        name="motor_rotor_spin",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[-1.0, 0.0, 0.0],
        armature=0.005,
        damping=[0.002, 0.0, 0.0],
    )
    rotor.add_geom(
        classes.visual,
        name="motor_rotor_visual",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.012, 0.0],
        size=[0.010],
        rgba=[0.85, 0.75, 0.25, 1.0],
    )
    rotor.add_geom(
        classes.collision,
        name="motor_rotor_col",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.012, 0.0],
        size=[0.010],
        mass=0.22,
        rgba=[0.85, 0.75, 0.25, 0.45],
    )
    eq_rotor = spec.add_equality(
        name="eq_motor_rotor",
        type=mujoco.mjtEq.mjEQ_JOINT,
        name1="motor_rotor_spin",
        name2=CONVEYOR_DRIVE_JOINT,
    )
    eq_rotor.data = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    spec.add_exclude(bodyname1="conveyor_assembly", bodyname2="conveyor_motor_mount")
    spec.add_exclude(bodyname1="conveyor_motor_mount", bodyname2="conveyor_motor_rotor")
    spec.add_exclude(bodyname1="conveyor_assembly", bodyname2="conveyor_motor_rotor")


def _add_pusher_and_jam_shoe(
    spec: mujoco.MjSpec,
    conveyor: mujoco.MjsBody,
    classes: _GeomClasses,
    cfg: WorkcellConfig,
    y_start: float,
) -> None:
    rail_x = cfg.roller_half_width + 0.012
    pusher = conveyor.add_body(
        name="reject_pusher_body",
        pos=[rail_x + 0.025, cfg.conveyor_reject_y, cfg.conveyor_top_z + 0.028],
    )
    pusher.add_joint(
        name=REJECT_PUSHER_JOINT,
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[-1.0, 0.0, 0.0],
        range=[0.0, 0.22],
        armature=0.05,
        damping=[8.0, 0.0, 0.0],
    )
    _add_box_pair(
        pusher,
        classes,
        _BoxSpec(
            prefix="reject_pusher_pad",
            pos=[0.0, 0.0, 0.0],
            size=[0.012, 0.032, 0.022],
            mass=0.45,
            condim=4,
            friction=[0.7, 0.02, 0.001],
            visual_rgba=[0.85, 0.32, 0.16, 1.0],
            collision_rgba=[0.95, 0.45, 0.15, 0.45],
        ),
    )
    # Oversize touch site by +4 mm tangentially so corner contacts on the pad face always register.
    pusher.add_site(
        name="pusher_face_touch_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.012, 0.0, 0.0],
        size=[0.006, 0.036, 0.026],
        rgba=[0.95, 0.35, 0.20, 0.35],
    )
    spec.add_exclude(bodyname1="conveyor_assembly", bodyname2="reject_pusher_body")
    _add_position_servo(
        spec,
        REJECT_PUSHER_ACTUATOR,
        target=REJECT_PUSHER_JOINT,
        kp=160.0,
        ctrlrange=[0.0, 0.22],
        forcerange=[-16.0, 16.0],
    )

    # Physical 1-DoF friction jam shoe clamping 7 rollers beneath roller_12 to stall drive train.
    roller_z = cfg.conveyor_top_z - cfg.roller_radius
    jam_y = y_start + 12 * cfg.roller_pitch
    jam_shoe = conveyor.add_body(
        name="jam_shoe_body",
        pos=[0.0, jam_y, roller_z - cfg.roller_radius - 0.016],
    )
    jam_shoe.add_joint(
        name=JAM_SHOE_JOINT,
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, 1.0],
        range=[0.0, 0.018],
        armature=0.05,
        damping=[20.0, 0.0, 0.0],
    )
    _add_box_pair(
        jam_shoe,
        classes,
        _BoxSpec(
            prefix="jam_shoe_pad",
            pos=[0.0, 0.0, 0.0],
            size=[0.065, 0.130, 0.008],
            mass=1.2,
            condim=4,
            friction=[3.0, 0.05, 0.002],
            visual_rgba=[0.78, 0.18, 0.18, 1.0],
            collision_rgba=[0.95, 0.20, 0.20, 0.50],
        ),
    )
    spec.add_exclude(bodyname1="conveyor_assembly", bodyname2="jam_shoe_body")
    _add_position_servo(
        spec,
        JAM_SHOE_ACTUATOR,
        target=JAM_SHOE_JOINT,
        kp=120000.0,
        ctrlrange=[0.0, 0.018],
        forcerange=[-2400.0, 2400.0],
    )


def _add_conveyor_system(
    spec: mujoco.MjSpec,
    classes: _GeomClasses,
    cfg: WorkcellConfig,
) -> None:
    roller_z = cfg.conveyor_top_z - cfg.roller_radius
    frame_half_len = (cfg.roller_count * cfg.roller_pitch) * 0.5 + 0.03
    conveyor = spec.worldbody.add_body(name="conveyor_assembly", pos=[cfg.conveyor_x, 0.0, 0.0])

    # Keep base below jam_shoe travel envelope.
    base_top_z = roller_z - cfg.roller_radius - 0.030
    _add_box_pair(
        conveyor,
        classes,
        _BoxSpec(
            prefix="conveyor_base",
            pos=[0.0, 0.0, base_top_z * 0.5],
            size=[cfg.roller_half_width + 0.025, frame_half_len, base_top_z * 0.5],
            visual_rgba=[0.18, 0.21, 0.26, 1.0],
            collision_rgba=[0.20, 0.65, 0.35, 0.40],
        ),
    )

    rail_x = cfg.roller_half_width + 0.012
    _add_split_rail(conveyor, classes, "right", rail_x, cfg)
    _add_split_rail(conveyor, classes, "left", -rail_x, cfg)

    y_start = _add_conveyor_rollers(spec, conveyor, classes, cfg)
    _add_motor_mount(spec, conveyor, classes, cfg, y_start)
    _add_pusher_and_jam_shoe(spec, conveyor, classes, cfg, y_start)

    pe_coords = (
        ("pe_infeed", cfg.conveyor_infeed_y),
        ("pe_aoi", cfg.conveyor_aoi_y),
        ("pe_reject", cfg.conveyor_reject_y),
        ("pe_pick", cfg.conveyor_pick_y),
    )
    for pe_name, pe_y in pe_coords:
        conveyor.add_site(
            name=f"{pe_name}_site",
            group=4,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[rail_x - 0.010, pe_y, cfg.conveyor_top_z + cfg.workpiece_half_size[2]],
            zaxis=[-1.0, 0.0, 0.0],
            size=[0.005, 0.005, 0.005],
            rgba=[0.10, 0.85, 0.90, 0.40],
        )

    spec.worldbody.add_site(
        name=CONVEYOR_PICK_SITE_NAME,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cfg.conveyor_x, cfg.conveyor_pick_y, cfg.conveyor_top_z + cfg.workpiece_half_size[2]],
        size=list(cfg.workpiece_half_size),
        rgba=[0.15, 0.80, 0.85, 0.35],
    )


def _add_bin(
    spec: mujoco.MjSpec,
    classes: _GeomClasses,
    cfg: WorkcellConfig,
    bin_spec: _BinSpec,
) -> None:
    inner = cfg.bin_inner_half_xy
    wall_t = cfg.bin_wall_thickness
    outer = inner + wall_t
    floor_half_z = cfg.bin_floor_z * 0.5
    wall_half_z = cfg.bin_wall_height * 0.5
    wall_center_z = cfg.bin_floor_z + wall_half_z
    wall_offset = inner + wall_t * 0.5

    bin_body = spec.worldbody.add_body(
        name=bin_spec.name, pos=[bin_spec.xy[0], bin_spec.xy[1], 0.0]
    )
    wall_col_rgba = [0.25, 0.55, 0.90, 0.45]

    _add_box_pair(
        bin_body,
        classes,
        _BoxSpec(
            prefix=f"{bin_spec.name}_bottom",
            pos=[0.0, 0.0, floor_half_z],
            size=[outer, outer, floor_half_z],
            visual_rgba=bin_spec.color_rgba,
            collision_rgba=[0.20, 0.75, 0.35, 0.45],
        ),
    )
    wall_specs = (
        ("wall_front", [wall_offset, 0.0, wall_center_z], [wall_t * 0.5, outer, wall_half_z]),
        ("wall_back", [-wall_offset, 0.0, wall_center_z], [wall_t * 0.5, outer, wall_half_z]),
        ("wall_left", [0.0, wall_offset, wall_center_z], [inner, wall_t * 0.5, wall_half_z]),
        ("wall_right", [0.0, -wall_offset, wall_center_z], [inner, wall_t * 0.5, wall_half_z]),
    )
    for suffix, w_pos, w_size in wall_specs:
        _add_box_pair(
            bin_body,
            classes,
            _BoxSpec(
                prefix=f"{bin_spec.name}_{suffix}",
                pos=w_pos,
                size=w_size,
                visual_rgba=bin_spec.color_rgba,
                collision_rgba=wall_col_rgba,
            ),
        )

    place_z = cfg.bin_floor_z + cfg.workpiece_half_size[2] + 0.015
    bin_body.add_site(
        name=bin_spec.site_name,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, place_z],
        size=[0.025, 0.025, 0.015],
        rgba=[0.15, 0.80, 0.85, 0.35],
    )
    bin_body.add_site(
        name=bin_spec.touch_site_name,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, cfg.bin_floor_z],
        size=[inner, inner, 0.008],
        rgba=[0.20, 0.85, 0.55, 0.30],
    )


def _add_parallel_gripper(wrist3_body: mujoco.MjsBody, classes: _GeomClasses) -> None:
    _add_box_pair(
        wrist3_body,
        classes,
        _BoxSpec(
            prefix="gripper_palm",
            pos=[0.0, 0.0, 0.062],
            size=[0.022, 0.055, 0.014],
            mass=0.30,
            visual_rgba=[0.18, 0.20, 0.24, 1.0],
            collision_rgba=[0.95, 0.55, 0.15, 0.45],
        ),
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
        ("finger_left", [0.0, 0.010, 0.076], [0.0, 1.0, 0.0], -0.008),
        ("finger_right", [0.0, -0.010, 0.076], [0.0, -1.0, 0.0], 0.008),
    )
    for finger_name, f_pos, f_axis, pad_y in finger_specs:
        f_body = wrist3_body.add_body(name=f"{finger_name}_link", pos=f_pos)
        f_body.add_joint(
            name=finger_name,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=f_axis,
            range=[0.0, 0.038],
            armature=0.01,
            damping=[2.0, 0.0, 0.0],
        )
        _add_box_pair(
            f_body,
            classes,
            _BoxSpec(
                prefix=finger_name,
                pos=[0.0, 0.0, 0.034],
                size=[0.018, 0.008, 0.034],
                mass=0.08,
                condim=4,
                friction=[1.2, 0.02, 0.001],
                visual_rgba=[0.85, 0.72, 0.15, 1.0],
                collision_rgba=[0.90, 0.80, 0.15, 0.50],
            ),
        )
        # Oversize touch site by +4 mm on X and Z so corner grasp contacts register reliably.
        f_body.add_site(
            name=f"touch_{finger_name}_site",
            group=4,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, pad_y, 0.034],
            size=[0.022, 0.006, 0.038],
            rgba=[0.95, 0.80, 0.20, 0.35],
        )


def _add_robot_arm(spec: mujoco.MjSpec, classes: _GeomClasses) -> None:
    pedestal = spec.worldbody.add_body(name="robot_pedestal", pos=[0.0, 0.0, 0.0])
    pedestal.add_geom(
        classes.visual,
        name="pedestal_visual",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.15],
        size=[0.10, 0.15],
        rgba=[0.22, 0.25, 0.30, 1.0],
    )
    pedestal.add_geom(
        classes.collision,
        name="pedestal_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.15],
        size=[0.10, 0.15],
        rgba=[0.20, 0.75, 0.35, 0.45],
    )

    link_defs = (
        (
            "shoulder_pan_link",
            "shoulder_pan",
            [0.0, 0.0, 0.30],
            [0.0, 0.0, 1.0],
            [-math.pi, math.pi],
            0.10,
            4.0,
            0.08,
            0.065,
            2.2,
            [0.88, 0.45, 0.14, 1.0],
            3000.0,
            [-180.0, 180.0],
        ),
        (
            "upper_arm_link",
            "shoulder_lift",
            [0.0, 0.0, 0.08],
            [0.0, 1.0, 0.0],
            [-2.4, 2.4],
            0.10,
            4.0,
            0.42,
            0.050,
            2.8,
            [0.82, 0.85, 0.88, 1.0],
            6000.0,
            [-240.0, 240.0],
        ),
        (
            "forearm_link",
            "elbow",
            [0.0, 0.0, 0.42],
            [0.0, 1.0, 0.0],
            [0.15, 2.75],
            0.08,
            3.0,
            0.38,
            0.042,
            1.9,
            [0.88, 0.45, 0.14, 1.0],
            5000.0,
            [-200.0, 200.0],
        ),
        (
            "wrist_1_link",
            "wrist_1",
            [0.0, 0.0, 0.38],
            [0.0, 1.0, 0.0],
            [-2.8, 2.8],
            0.04,
            1.5,
            0.06,
            0.036,
            0.8,
            [0.30, 0.33, 0.38, 1.0],
            1800.0,
            [-90.0, 90.0],
        ),
        (
            "wrist_2_link",
            "wrist_2",
            [0.0, 0.0, 0.06],
            [1.0, 0.0, 0.0],
            [-1.5, 1.5],
            0.04,
            1.5,
            0.05,
            0.032,
            0.6,
            [0.82, 0.85, 0.88, 1.0],
            1800.0,
            [-90.0, 90.0],
        ),
        (
            "wrist_3_link",
            "wrist_3",
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 1.0],
            [-math.pi, math.pi],
            0.02,
            0.8,
            0.045,
            0.028,
            0.45,
            [0.25, 0.28, 0.32, 1.0],
            1000.0,
            [-60.0, 60.0],
        ),
    )

    parent = pedestal
    for (
        body_name,
        joint_name,
        pos,
        axis,
        j_range,
        armature,
        damping,
        length,
        radius,
        mass,
        rgba,
        kp,
        f_range,
    ) in link_defs:
        link = parent.add_body(name=body_name, pos=pos)
        link.add_joint(
            name=joint_name,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=axis,
            range=j_range,
            armature=armature,
            damping=[damping, 0.0, 0.0],
        )
        _add_capsule_link(
            link,
            classes,
            _CapsuleSpec(
                prefix=joint_name,
                fromto=[0.0, 0.0, 0.0, 0.0, 0.0, length],
                radius=radius,
                mass=mass,
                visual_rgba=rgba,
            ),
        )
        _add_position_servo(spec, joint_name, kp=kp, ctrlrange=j_range, forcerange=f_range)
        parent = link

    _add_parallel_gripper(parent, classes)
    for finger_name in GRIPPER_JOINT_NAMES:
        _add_position_servo(
            spec,
            finger_name,
            kp=600.0,
            ctrlrange=[0.0, 0.038],
            forcerange=[-60.0, 60.0],
        )

    excluded_pairs = (
        ("robot_pedestal", "shoulder_pan_link"),
        ("shoulder_pan_link", "upper_arm_link"),
        ("upper_arm_link", "forearm_link"),
        ("forearm_link", "wrist_1_link"),
        ("forearm_link", "wrist_2_link"),
        ("wrist_1_link", "wrist_2_link"),
        ("wrist_1_link", "wrist_3_link"),
        ("wrist_2_link", "wrist_3_link"),
        ("wrist_3_link", "finger_left_link"),
        ("wrist_3_link", "finger_right_link"),
    )
    for body_a, body_b in excluded_pairs:
        spec.add_exclude(bodyname1=body_a, bodyname2=body_b)


def _add_workpiece_pool(
    spec: mujoco.MjSpec,
    classes: _GeomClasses,
    cfg: WorkcellConfig,
) -> None:
    spawn_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
    for idx in range(WORKPIECE_POOL_SIZE):
        pos = (
            [cfg.conveyor_x, cfg.conveyor_infeed_y, spawn_z]
            if idx == 0
            else [-1.5, -0.6 + idx * 0.16, 0.026]
        )
        wp = spec.worldbody.add_body(name=workpiece_body_name(idx), pos=pos)
        wp.add_joint(name=workpiece_joint_name(idx), type=mujoco.mjtJoint.mjJNT_FREE)
        _add_box_pair(
            wp,
            classes,
            _BoxSpec(
                prefix=workpiece_body_name(idx),
                pos=[0.0, 0.0, 0.0],
                size=list(cfg.workpiece_half_size),
                mass=cfg.workpiece_mass,
                condim=4,
                friction=[0.90, 0.02, 0.001],
                visual_rgba=[0.92, 0.82, 0.24, 1.0],
                collision_rgba=[0.20, 0.75, 0.35, 0.50],
            ),
        )


def _add_sensors(spec: mujoco.MjSpec) -> None:
    for pe_name in PHOTOEYE_SENSOR_NAMES:
        rf = spec.add_sensor(
            name=pe_name,
            type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"{pe_name}_site",
            cutoff=0.17,
        )
        rf.intprm = [1, 0, 0]

    touch_bindings = (
        ("touch_finger_left", "touch_finger_left_site"),
        ("touch_finger_right", "touch_finger_right_site"),
        ("touch_good_bin_floor", "good_bin_touch_site"),
        ("touch_reject_bin_floor", "reject_bin_touch_site"),
        ("touch_pusher_face", "pusher_face_touch_site"),
    )
    for sens_name, site_name in touch_bindings:
        spec.add_sensor(
            name=sens_name,
            type=mujoco.mjtSensor.mjSENS_TOUCH,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=site_name,
        )

    spec.add_sensor(
        name="accel_motor_mount",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="motor_mount_accel_site",
    )

    monitored_joints = (
        CONVEYOR_DRIVE_JOINT,
        REJECT_PUSHER_JOINT,
        JAM_SHOE_JOINT,
        *ARM_JOINT_NAMES,
        *GRIPPER_JOINT_NAMES,
    )
    for j_name in monitored_joints:
        spec.add_sensor(
            name=f"jpos_{j_name}",
            type=mujoco.mjtSensor.mjSENS_JOINTPOS,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            objname=j_name,
        )
        spec.add_sensor(
            name=f"jvel_{j_name}",
            type=mujoco.mjtSensor.mjSENS_JOINTVEL,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            objname=j_name,
        )

    for act_name in ALL_ACTUATOR_NAMES:
        spec.add_sensor(
            name=f"afrc_{act_name}",
            type=mujoco.mjtSensor.mjSENS_ACTUATORFRC,
            objtype=mujoco.mjtObj.mjOBJ_ACTUATOR,
            objname=act_name,
        )


def build_workcell_spec(config: WorkcellConfig | None = None) -> mujoco.MjSpec:
    """Author the coupled v2 workcell procedurally using MuJoCo MjSpec."""
    cfg = config or WorkcellConfig()
    spec = mujoco.MjSpec()
    spec.modelname = "open_workcell_v2"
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
    collision_class.geom.friction = [0.85, 0.02, 0.001]
    collision_class.geom.solref = [0.005, 1.0]
    collision_class.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    classes = _GeomClasses(visual=visual_class, collision=collision_class)

    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.1],
        group=0,
        rgba=[0.18, 0.20, 0.24, 1.0],
        condim=4,
        friction=[0.85, 0.02, 0.001],
    )
    spec.worldbody.add_light(
        name="studio_key_light",
        pos=[0.6, 0.0, 2.4],
        dir=[0.0, 0.0, -1.0],
        diffuse=[0.85, 0.85, 0.85],
    )
    spec.worldbody.add_camera(
        name=OVERHEAD_CAM_NAME,
        pos=[cfg.conveyor_x, cfg.conveyor_aoi_y, 1.10],
        xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        fovy=45.0,
    )

    _add_conveyor_system(spec, classes, cfg)
    _add_robot_arm(spec, classes)
    _add_bin(
        spec,
        classes,
        cfg,
        _BinSpec(
            name=GOOD_BIN_BODY_NAME,
            site_name=GOOD_BIN_SITE_NAME,
            touch_site_name="good_bin_touch_site",
            xy=cfg.good_bin_xy,
            color_rgba=[0.18, 0.62, 0.34, 1.0],
        ),
    )
    _add_bin(
        spec,
        classes,
        cfg,
        _BinSpec(
            name=REJECT_BIN_BODY_NAME,
            site_name=REJECT_BIN_SITE_NAME,
            touch_site_name="reject_bin_touch_site",
            xy=cfg.reject_bin_xy,
            color_rgba=[0.74, 0.22, 0.22, 1.0],
        ),
    )
    _add_workpiece_pool(spec, classes, cfg)
    _add_sensors(spec)

    return spec


def reset_workcell_to_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: WorkcellConfig | None = None,
) -> None:
    """Reset joints, actuators, workpieces, and jam shoe to nominal startup pose."""
    cfg = config or WorkcellConfig()
    mujoco.mj_resetData(model, data)

    data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 0.0
    data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.0
    data.actuator(JAM_SHOE_ACTUATOR).ctrl[0] = 0.0

    for j_name, q_val in zip(ARM_JOINT_NAMES, cfg.home_qpos, strict=True):
        data.joint(j_name).qpos[0] = q_val
        data.actuator(j_name).ctrl[0] = q_val

    for f_name in GRIPPER_JOINT_NAMES:
        data.joint(f_name).qpos[0] = cfg.gripper_open_pos
        data.actuator(f_name).ctrl[0] = cfg.gripper_open_pos

    spawn_z = cfg.conveyor_top_z + cfg.workpiece_half_size[2] + 0.001
    for idx in range(WORKPIECE_POOL_SIZE):
        pos = (
            [cfg.conveyor_x, cfg.conveyor_infeed_y, spawn_z]
            if idx == 0
            else [-1.5, -0.6 + idx * 0.16, 0.026]
        )
        data.joint(workpiece_joint_name(idx)).qpos[:] = [*pos, 1.0, 0.0, 0.0, 0.0]

    mujoco.mj_forward(model, data)


def compile_workcell(
    config: WorkcellConfig | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the workcell MjSpec and initialize MjData at nominal home state."""
    cfg = config or WorkcellConfig()
    spec = build_workcell_spec(cfg)
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_workcell_to_home(model, data, cfg)
    return model, data


def is_position_in_bin(
    pos: NDArray[np.float64],
    bin_xy: tuple[float, float],
    config: WorkcellConfig | None = None,
) -> bool:
    """Return True if a 3D workpiece center sits inside the target bin cavity."""
    cfg = config or WorkcellConfig()
    margin = cfg.bin_inner_half_xy - cfg.workpiece_half_size[0] * 0.5
    in_x = abs(float(pos[0]) - bin_xy[0]) <= margin
    in_y = abs(float(pos[1]) - bin_xy[1]) <= margin
    in_z = cfg.bin_floor_z <= float(pos[2]) <= cfg.bin_floor_z + cfg.bin_wall_height
    return in_x and in_y and in_z
