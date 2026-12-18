# open-workcell

**Coupled 500 Hz MuJoCo 3D Robotics + Industrial PLC, OT/IIoT & ISA-101 SCADA Digital Twin**

[![CI](https://github.com/50kthaipat/open-workcell/actions/workflows/ci.yml/badge.svg)](https://github.com/50kthaipat/open-workcell/actions/workflows/ci.yml)
[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=50kthaipat_open-workcell&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=50kthaipat_open-workcell)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![MuJoCo 4.x](https://img.shields.io/badge/MuJoCo-4.x-0891B2.svg)](https://mujoco.org/)

![open-workcell live coupled MuJoCo sorting, AOI inspection, and pneumatic reject demo](docs/demo.gif)

**No decoupled mock math.** In `open-workcell`, one live **500 Hz MuJoCo 4.x** physics simulation (`MjSpec` / `MjModel` / `MjData`) is the sole physical plant. Every belt velocity, motor shaft torque, derived current, lumped RC motor temperature, ISO 10816 accelerometer vibration RMS, photoeye beam break, bin-floor touch count, physical conveyor jam, and Safe Torque Off (STO) brake originates directly from MuJoCo physics and is bidirectionally controlled over live **Modbus TCP**, **OPC-UA**, **MQTT Sparkplug-B / SQLite WAL**, **MuJoCo Studio 3D**, and an **ISA-101 High-Performance Web HMI**.

---

## Architecture

```mermaid
flowchart TB
    subgraph PLANT["PhysicsPlant (500 Hz, dt = 2 ms — Sole Owner of MjModel / MjData)"]
        MJ["Procedural MjSpec Scene\n(26-Roller MDR Conveyor, 6-DoF Arm, Pusher, Jam Shoe)"]
        SENS["Named MuJoCo Sensors\n(rangefinder, touch, jointpos/vel, actuatorfrc, accel)"]
        PHYS["MotorPhysicsModel\n(Torque -> Current, RC Thermal, ISO 10816 Vib RMS)"]
        GATE["SafetyGate\n(Physical STO forcerange=[0,0], Fail-Safe Brakes)"]
        MJ --> SENS --> PHYS
        GATE --> MJ
    end

    subgraph PLC["PlcRuntime (50 Hz / 20 ms Scan Cycle)"]
        SM["8-State WorkcellStateMachine\n+ Physical Fault Detectors (Jam / Overheat / Collision)"]
        BUS["WorkcellBus\n(Priority E-STOP / STOP Bypass)"]
        BUS --> SM
    end

    PHYS -->|"PlantSensorFrame"| SM
    SM -->|"ActuatorCommandFrame"| GATE

    subgraph OT["Live Bidirectional OT & IIoT"]
        MODBUS["Modbus TCP (:5020)\nFC01/02/03/04/05/06/15/16"]
        OPCUA["OPC-UA (:4840)\nWorkcell/* Tree & Methods"]
        EDGE["EdgeGateway\nMQTT Sparkplug-B + SQLite WAL S&F + OEE + IsolationForest PdM"]
        AOI["WorkcellAoiInspector\nOffscreen overhead_cam + OpenCV Pinhole (<3 mm) + Freeze Watchdog"]
    end

    subgraph UI["Operator Consoles"]
        SCADA["ISA-101 Dark Slate Web HMI (:8000)\nFastAPI REST + 10 Hz WebSocket + Live Camera Feeds"]
        STUDIO["MuJoCo Studio 3D (:8080)\nWorkcellSimPlugin + Dear ImGui ViewerPlugin"]
    end

    PLC <--> MODBUS
    PLC <--> OPCUA
    PLC <--> EDGE
    PLANT <--> AOI
    PLC <--> SCADA
    PLANT <--> STUDIO
```

---

## Key Engineering Highlights

- **Procedural MuJoCo 4.x Workcell (`robotics/spec/workcell.py`):** 26 mechanically coupled MDR conveyor rollers (`mjEQ_JOINT`), elastomer-suspended motor mount with eccentric rotor & live accelerometer, pneumatic reject diverter, deterministic 1-DoF friction jam shoe, 6-DoF robotic arm + parallel gripper, 8-part pool, and full `<sensor>` suite (`pe_*`, `touch_*`, `jpos_*`, `jvel_*`, `afrc_*`, `accel_motor_mount`).
- **World-Frame Damped Least Squares IK (`robotics/controller/ik.py`):** Sub-5 mm TCP accuracy with minimum-jerk trajectory interpolation and physical bin-floor touch confirmation (`> 0.4 N`).
- **IEC-Style Safety & Physical STO (`runtime/plant.py`, `plc/runtime.py`):** 8-state machine (`INIT`, `HOMING`, `IDLE`, `AUTO_RUN`, `MANUAL_JOG`, `PAUSE`, `FAULT`, `E_STOP`), priority E-Stop/Stop bus bypass, physical `actuator_forcerange = [0, 0]` + fail-safe mechanical brakes, bumpless re-energize, and guarded `RESET -> HOMING -> IDLE` recovery.
- **Bidirectional OT Servers (`ot/modbus_server.py`, `ot/opcua_server.py`):** Concurrent, non-clobbering Modbus TCP (`:5020`) and OPC-UA (`:4840`) servers with edge-tracked setpoint mirroring and live `workcell fault` wire CLI.
- **Overhead MuJoCo AOI Vision (`vision/aoi.py`):** Offscreen `mujoco.Renderer` (`overhead_cam`, debug rangefinder rays hidden) with exact pinhole ray-plane localization (`0.0–0.7 mm` error), 4-class OpenCV defect classification (`PASS`, `REJECT_SCRATCH`, `REJECT_MISALIGNED`, `REJECT_MISSING_LABEL`), anti-false-pass label coverage gate, and `CameraFreezeWatchdog`.
- **IIoT Edge Gateway (`iiot/`):** Thread-safe SQLite WAL Store-and-Forward buffer (`max_rows=100,000`, strict FIFO drain across crashes/disconnects), Sparkplug-B (`NBIRTH`/`DBIRTH`/`DDATA`/`NDEATH`/`DCMD`) + JSON MQTT, real-time OEE + THB scrap/downtime cost, and online `IsolationForest` + 6-sigma predictive maintenance alerting ahead of hard jam shutdowns.
- **ISA-101 High-Performance SCADA HMI (`scada/`):** Dark slate palette (`#111418`), semantic alarm colors paired with glyphs & text, persistent 56 px safety strip with `Shift+Esc` E-Stop and 1.2 s press-and-hold `RESET`, dead-man manual jog backed by a `150 ms` server watchdog, live 3D + AOI camera feeds, and isolated hatched Fault Injection Bench.
- **Verification Gauntlet (`gauntlet/`):** `T0`–`T4` physics/vision/PdM/safety benchmark suite with `.mcap` recording, deterministic tick-level episode forking, and paired HMAC-SHA256 Common Random Numbers (CRN) exact binomial McNemar testing.

---

## Verified Gauntlet Results (`workcell gauntlet`)

Executed live on the coupled 500 Hz MuJoCo plant + 50 Hz PLC + OpenCV AOI + `IsolationForest` PdM stack:

| Tier | Scenario | Result | Live Measured Telemetry |
| :--- | :--- | :---: | :--- |
| **T0** | Nominal AOI localization (`< 3 mm`) + 6-DoF pick-and-place to `good_bin` | **PASS** | `aoi_err=0.00 mm`, `verdict=PASS`, `bin_touch=1.57 N` |
| **T1** | CRN pose (`±8/15 mm`, `±5°`), mass (`0.14–0.18 kg`), & friction (`0.75–1.05`) jitter | **PASS** | `aoi_err=0.71 mm`, `verdict=PASS`, `bin_touch=1.76 N` |
| **T2** | All 3 adversarial defects (`SCRATCH`/`MISALIGNED`/`MISSING_LABEL`) + pneumatic divert | **PASS** | `all_3_defects_matched=True`, `false_passes=0`, `touch=1.47 N` |
| **T3** | Physical jam shoe -> current spike -> PdM alert -> `CONVEYOR_JAM` STO -> recovery | **PASS** | `peak_I=24.25 A`, `pdm=True`, `estop_lat=20.0 ms`, `recovered=True` |
| **T4** | Terminal faults (`camera_freeze` + moving-frame check, `dead_gripper`) -> clean abort | **PASS** | `camera_freeze_caught=True`, `spurious=0`, `dead_gripper_aborted=True` |

---

## Quickstart

### Local Python Environment
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 1. Check dependencies, MuJoCo Studio, and default OT/HMI ports
workcell doctor

# 2. Run static MJCF hygiene + live physics audit
workcell audit

# 3. Run the full T0-T4 verification gauntlet (with optional .mcap recording)
workcell gauntlet --tiers T0,T1,T2,T3,T4 --episodes 1 --mcap-dir ./artifacts/mcap

# 4. Launch the live coupled MuJoCo + PLC + Modbus (:5020) + OPC-UA (:4840) + ISA-101 HMI (:8000)
workcell sim --http-port 8000 --modbus-port 5020 --opcua-port 4840

# 5. In another terminal, inject & clear physical plant faults over live Modbus TCP or OPC-UA
workcell fault inject jam --via modbus --port 5020
workcell fault status --via opcua --port 4840 --json
workcell fault clear all --via modbus --port 5020

# 6. Optional: Launch interactive MuJoCo Studio 3D WebViewer (:8080)
workcell studio --port 8080
```

### Docker Compose (Core + Optional Profiles)
```bash
# Default core stack: Mosquitto MQTT (:1883) + Coupled Workcell SCADA/OT (:8000, :5020, :4840)
docker compose up --build

# Optional enterprise observability (Grafana :3000) & OT flows (Node-RED :1880)
docker compose --profile observability --profile flows up --build
```
All host ports bind to `127.0.0.1` by default, containers run as non-root `appuser`, and Python packages are installed with `--only-binary :all: --require-hashes`.

---

## OT Protocol Reference

| Protocol | Endpoint | Telemetry (Read-Only) | Commands & Control (Read/Write) |
| :--- | :--- | :--- | :--- |
| **Modbus TCP** | `:5020` (Unit `1`) | **DI 0–8:** `PE_INFEED/AOI/REJECT/PICK`, `GRIPPER_CONTACT`, `PUSHER_EXT`, `GUARD_OK`, `LIGHT_CURTAIN`, `STO_TORQUE`<br>**IR 0–24:** `STATE`, `FAULT`, `BELT_MMPS`, `TORQUE_CNM`, `CURRENT_MA`, `TEMP_DXC`, `VIB_X100`, `PUSHER_MM`, `TOTAL/GOOD/REJ`, `ARM_JPOS[6]`, `ARM_TRQ[6]`, `OEE_BP`, `ANOMALY_X1000` | **Coils 0–4:** `CONVEYOR_EN`, `PUSHER_CMD`, `GRIPPER_CLOSE`, `ESTOP_CMD` (self-clearing), `FAULT_RESET_PULSE`<br>**HR 0–9:** `STATION_CMD`, `BELT_SPEED_SP_MMPS`, `JOG_JPOS[6]` (mrad i16), `JOG_GRIPPER_UM`, `INJECT_PHYSICAL_FAULT` (`1..5`) |
| **OPC-UA** | `opc.tcp://127.0.0.1:4840/open-workcell/server/` | `Workcell/{Conveyor,Robot,Safety,OEE}/*` live mirrored variables | Writable nodes (`SpeedSetpointMps`, `RejectPusherCmd`, `InjectPhysicalJam`, `ThermalLoadMultiplier`) + Methods (`SendCommand`, `TriggerEstop`, `ResetSafety`) |
| **MQTT + WAL** | `127.0.0.1:1883` | Node: `spBv1.0/OpenWorkcell/{NBIRTH,NDEATH}/EdgeNode01`<br>Device: `spBv1.0/OpenWorkcell/{DBIRTH,DDATA}/EdgeNode01/Workcell01`<br>JSON: `open_workcell/v2/{telemetry,events/alarm}` | Subscribes `open_workcell/v2/cmd` & `spBv1.0/OpenWorkcell/DCMD/EdgeNode01/Workcell01`; zero-loss SQLite WAL buffering when offline |

---

## Quality & CI Discipline

Every pull request is independently reviewed and gated by GitHub Actions + SonarCloud Quality Gate:
- `ruff check` & `ruff format --check`
- `pyright` (strict type checking)
- `bandit -r src -q -ll` (security static analysis)
- `pytest --cov=open_workcell --cov-fail-under=85` (>92% line coverage across coupled physics, OT wire protocols, AOI vision, IIoT edge, SCADA HMI, and T0–T4 gauntlet)
