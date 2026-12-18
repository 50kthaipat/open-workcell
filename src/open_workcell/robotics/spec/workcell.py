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
JAM_BLOCK_BODY_NAME = "jam_block"
JAM_BLOCK_JOINT_NAME = "jam_block_free"
WORKPIECE_POOL_SIZE = 8


def workpiece_body_name(index: int) -> str:
    return f"workpiece_{index}"


def workpiece_joint_name(index: int) -> str:
    return f"workpiece_{index}_free"


@dataclass(frozen=True)
class WorkcellConfig:
    """SI-unit dimensions and physical tuning for the coupled v2 workcell."""

    timestep: float = 0.002
    conveyor_x: float = 0.45
    conveyor_top_z: float = 0.30
    roller_count: int = 26
    roller_radius: float = 0.017
    roller_pitch: float = 0.036
    roller_half_width: float = 0.075
    workpiece_half_size: tuple[float, float, float] = (0.025, 0.025, 0.025)
    workpiece_mass: float = 0.16
    conveyor_infeed_y: float = -0.39
    conveyor_aoi_y: float = -0.05
    conveyor_reject_y: float = 0.18
    conveyor_pick_y: float = 0.34
    good_bin_xy: tuple[float, float] = (0.0, 0.45)
    reject_bin_xy: tuple[float, float] = (0.14, 0.18)
    bin_floor_z: float = 0.15
    bin_inner_half_xy: float = 0.125
    bin_wall_thickness: float = 0.015
    bin_wall_height: float = 0.10
    gripper_open_pos: float = 0.035
    gripper_closed_pos: float = 0.005
    home_qpos: tuple[float, ...] = (0.0, -0.35, 1.85, math.pi - 1.50, 0.0, 0.0)


def _add_box_pair(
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
    geom = body.add_geom(
        collision_class,
        name=f"{name_prefix}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=collision_rgba,
    )
    if mass is not None:
        geom.mass = mass
    if condim is not None:
        geom.condim = condim
    if friction is not None:
        geom.friction = friction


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


def _add_conveyor_and_pusher(
    spec: mujoco.MjSpec,
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
    cfg: WorkcellConfig,
) -> None:
    roller_z = cfg.conveyor_top_z - cfg.roller_radius
    frame_half_len = (cfg.roller_count * cfg.roller_pitch) * 0.5 + 0.03
    conveyor = spec.worldbody.add_body(name="conveyor_assembly", pos=[cfg.conveyor_x, 0.0, 0.0])

    # Support legs and side rails (left rail split around the reject chute cutout).
    _add_box_pair(
        conveyor,
        "conveyor_base",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, (roller_z - cfg.roller_radius) * 0.5],
        size=[cfg.roller_half_width + 0.025, frame_half_len, (roller_z - cfg.roller_radius) * 0.5],
        visual_rgba=[0.18, 0.21, 0.26, 1.0],
        collision_rgba=[0.20, 0.65, 0.35, 0.40],
    )
    rail_z = cfg.conveyor_top_z + 0.022
    rail_half_h = 0.022
    rail_x = cfg.roller_half_width + 0.012
    _add_box_pair(
        conveyor,
        "conveyor_rail_right",
        visual_class,
        collision_class,
        pos=[rail_x, 0.0, rail_z],
        size=[0.008, frame_half_len, rail_half_h],
        visual_rgba=[0.30, 0.35, 0.42, 1.0],
        collision_rgba=[0.25, 0.55, 0.90, 0.40],
    )
    # Left rail split around reject chute Y in [0.11, 0.25].
    _add_box_pair(
        conveyor,
        "conveyor_rail_left_upstream",
        visual_class,
        collision_class,
        pos=[-rail_x, -0.19, rail_z],
        size=[0.008, 0.30, rail_half_h],
        visual_rgba=[0.30, 0.35, 0.42, 1.0],
        collision_rgba=[0.25, 0.55, 0.90, 0.40],
    )
    _add_box_pair(
        conveyor,
        "conveyor_rail_left_downstream",
        visual_class,
        collision_class,
        pos=[-rail_x, 0.37, rail_z],
        size=[0.008, 0.12, rail_half_h],
        visual_rgba=[0.30, 0.35, 0.42, 1.0],
        collision_rgba=[0.25, 0.55, 0.90, 0.40],
    )

    # 20 mechanically coupled MDR rollers driven by roller_0 (`conveyor_drive_shaft`).
    # Axis [-1, 0, 0] ensures positive angular velocity omega > 0 rolls parts along +Y.
    y_start = -0.5 * (cfg.roller_count - 1) * cfg.roller_pitch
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
            visual_class,
            name=f"conveyor_roller_{idx}_visual",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[cfg.roller_radius, cfg.roller_half_width],
            euler=[0.0, math.pi * 0.5, 0.0],
            rgba=[0.52, 0.56, 0.62, 1.0] if idx % 2 == 0 else [0.44, 0.48, 0.54, 1.0],
        )
        roller_body.add_geom(
            collision_class,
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

    # Elastomer-mounted motor housing for real physical vibration readout via accelerometer.
    motor_mount = conveyor.add_body(
        name="conveyor_motor_mount", pos=[rail_x + 0.06, y_start, roller_z]
    )
    motor_mount.add_joint(
        name="motor_mount_vib_y",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 1.0, 0.0],
        stiffness=8000.0,
        damping=[12.0, 0.0, 0.0],
        range=[-0.008, 0.008],
    )
    motor_mount.add_joint(
        name="motor_mount_vib_z",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, 1.0],
        stiffness=8000.0,
        damping=[12.0, 0.0, 0.0],
        range=[-0.008, 0.008],
    )
    _add_box_pair(
        motor_mount,
        "conveyor_motor_housing",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, 0.0],
        size=[0.045, 0.055, 0.045],
        mass=1.8,
        visual_rgba=[0.16, 0.36, 0.56, 1.0],
        collision_rgba=[0.90, 0.55, 0.15, 0.45],
    )
    motor_mount.add_site(
        name="motor_mount_accel_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.045],
        size=[0.008],
        rgba=[0.15, 0.80, 0.90, 0.40],
    )
    spec.add_exclude(bodyname1="conveyor_assembly", bodyname2="conveyor_motor_mount")

    # Pneumatic reject pusher sliding along -X across the conveyor at Y = conveyor_reject_y.
    pusher = conveyor.add_body(
        name="reject_pusher_body",
        pos=[rail_x + 0.025, cfg.conveyor_reject_y, cfg.conveyor_top_z + 0.028],
    )
    pusher.add_joint(
        name=REJECT_PUSHER_JOINT,
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[-1.0, 0.0, 0.0],
        range=[0.0, 0.18],
        armature=0.05,
        damping=[8.0, 0.0, 0.0],
    )
    _add_box_pair(
        pusher,
        "reject_pusher_pad",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, 0.0],
        size=[0.012, 0.032, 0.022],
        mass=0.45,
        condim=4,
        friction=[0.7, 0.02, 0.001],
        visual_rgba=[0.85, 0.32, 0.16, 1.0],
        collision_rgba=[0.95, 0.45, 0.15, 0.45],
    )
    pusher.add_site(
        name="pusher_face_touch_site",
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.014, 0.0, 0.0],
        size=[0.004, 0.030, 0.020],
        rgba=[0.95, 0.35, 0.20, 0.35],
    )
    spec.add_exclude(bodyname1="conveyor_assembly", bodyname2="reject_pusher_body")
    _add_position_servo(
        spec,
        REJECT_PUSHER_ACTUATOR,
        target=REJECT_PUSHER_JOINT,
        kp=1800.0,
        ctrlrange=[0.0, 0.18],
        forcerange=[-120.0, 120.0],
    )

    # Photoeye rangefinder sites aiming along -X at workpiece mid-height.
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
    name: str,
    site_name: str,
    touch_site_name: str,
    xy: tuple[float, float],
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
    cfg: WorkcellConfig,
    color_rgba: list[float],
) -> None:
    inner = cfg.bin_inner_half_xy
    wall_t = cfg.bin_wall_thickness
    outer = inner + wall_t
    floor_half_z = cfg.bin_floor_z * 0.5
    wall_half_z = cfg.bin_wall_height * 0.5
    wall_center_z = cfg.bin_floor_z + wall_half_z
    wall_offset = inner + wall_t * 0.5

    bin_body = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], 0.0])
    wall_col_rgba = [0.25, 0.55, 0.90, 0.45]

    _add_box_pair(
        bin_body,
        f"{name}_bottom",
        visual_class,
        collision_class,
        pos=[0.0, 0.0, floor_half_z],
        size=[outer, outer, floor_half_z],
        visual_rgba=color_rgba,
        collision_rgba=[0.20, 0.75, 0.35, 0.45],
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
            f"{name}_{suffix}",
            visual_class,
            collision_class,
            pos=w_pos,
            size=w_size,
            visual_rgba=color_rgba,
            collision_rgba=wall_col_rgba,
        )

    place_z = cfg.bin_floor_z + cfg.workpiece_half_size[2] + 0.015
    bin_body.add_site(
        name=site_name,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, place_z],
        size=[0.025, 0.025, 0.015],
        rgba=[0.15, 0.80, 0.85, 0.35],
    )
    bin_body.add_site(
        name=touch_site_name,
        group=4,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, cfg.bin_floor_z + 0.004],
        size=[inner - 0.005, inner - 0.005, 0.006],
        rgba=[0.20, 0.85, 0.55, 0.30],
    )


def _add_robot_arm(
    spec: mujoco.MjSpec,
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
) -> None:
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

    pan_range = [-math.pi, math.pi]
    lift_range = [-2.4, 2.4]
    elbow_range = [0.15, 2.75]
    wrist1_range = [-2.8, 2.8]
    wrist2_range = [-1.5, 1.5]
    wrist3_range = [-math.pi, math.pi]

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

    _add_box_pair(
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
            finger_name,
            visual_class,
            collision_class,
            pos=[0.0, 0.0, 0.034],
            size=[0.018, 0.008, 0.034],
            mass=0.08,
            condim=4,
            friction=[1.2, 0.02, 0.001],
            visual_rgba=[0.85, 0.72, 0.15, 1.0],
            collision_rgba=[0.90, 0.80, 0.15, 0.50],
        )
        f_body.add_site(
            name=f"touch_{finger_name}_site",
            group=4,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, pad_y, 0.034],
            size=[0.016, 0.003, 0.030],
            rgba=[0.95, 0.80, 0.20, 0.35],
        )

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


def _add_workpiece_pool_and_jam_block(
    spec: mujoco.MjSpec,
    visual_class: mujoco.MjsDefault,
    collision_class: mujoco.MjsDefault,
    cfg: WorkcellConfig,
) -> None:
    # Slot 0 spawns at infeed; slots 1..7 park cleanly off-table until spawned by PartFeeder.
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
            workpiece_body_name(idx),
            visual_class,
            collision_class,
            pos=[0.0, 0.0, 0.0],
            size=list(cfg.workpiece_half_size),
            mass=cfg.workpiece_mass,
            condim=4,
            friction=[0.90, 0.02, 0.001],
            visual_rgba=[0.92, 0.82, 0.24, 1.0],
            collision_rgba=[0.20, 0.75, 0.35, 0.50],
        )

    # Heavy physical jam block parked off-table; wide enough to wedge between both guide rails.
    jam = spec.worldbody.add_body(name=JAM_BLOCK_BODY_NAME, pos=[-1.8, 0.0, 0.041])
    jam.add_joint(name=JAM_BLOCK_JOINT_NAME, type=mujoco.mjtJoint.mjJNT_FREE)
    _add_box_pair(
        jam,
        JAM_BLOCK_BODY_NAME,
        visual_class,
        collision_class,
        pos=[0.0, 0.0, 0.0],
        size=[0.080, 0.045, 0.040],
        mass=18.0,
        condim=4,
        friction=[1.6, 0.05, 0.002],
        visual_rgba=[0.78, 0.18, 0.18, 1.0],
        collision_rgba=[0.95, 0.20, 0.20, 0.55],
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
        # intprm[0]=1 outputs scalar hit distance only (MuJoCo 4.x rangefinder data mask).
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

    _add_conveyor_and_pusher(spec, visual_class, collision_class, cfg)
    _add_robot_arm(spec, visual_class, collision_class)
    _add_bin(
        spec,
        GOOD_BIN_BODY_NAME,
        GOOD_BIN_SITE_NAME,
        "good_bin_touch_site",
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
        "reject_bin_touch_site",
        cfg.reject_bin_xy,
        visual_class,
        collision_class,
        cfg,
        color_rgba=[0.74, 0.22, 0.22, 1.0],
    )
    _add_workpiece_pool_and_jam_block(spec, visual_class, collision_class, cfg)
    _add_sensors(spec)

    return spec


def reset_workcell_to_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: WorkcellConfig | None = None,
) -> None:
    """Reset joints, actuators, workpieces, and jam block to nominal startup pose."""
    cfg = config or WorkcellConfig()
    mujoco.mj_resetData(model, data)

    data.actuator(CONVEYOR_DRIVE_ACTUATOR).ctrl[0] = 0.0
    data.actuator(REJECT_PUSHER_ACTUATOR).ctrl[0] = 0.0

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

    data.joint(JAM_BLOCK_JOINT_NAME).qpos[:] = [-1.8, 0.0, 0.041, 1.0, 0.0, 0.0, 0.0]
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
