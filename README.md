# open-workcell

Autonomous industrial inspection and 6-DoF pick-and-place workcell bridging **OT protocols (OPC-UA & Modbus TCP)**, **MuJoCo physics + Jacobian IK**, **OpenCV automated optical inspection (AOI)**, and **resilient IIoT edge buffering + OEE/ML analytics**.

![open-workcell closed-loop MuJoCo AOI pick-and-place demo](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
    CAM["MuJoCo Overhead Camera"] --> AOI["OpenCV AOI Inspector\n(Localization + Defect Gate)"]
    AOI -->|PASS / REJECT| PLC["PLC & Line Simulator\n(Modbus TCP + OPC-UA)"]
    AOI -->|World XY + Verdict| IK["6-DoF Jacobian IK\n& Pick-and-Place Arm"]
    PLC -->|Telemetry Stream| EDGE["SQLite Store-and-Forward\nEdge Gateway"]
    EDGE -->|FIFO Replay| MQTT["MQTT Broker"]
    PLC --> ANALYTICS["OEE + THB Cost\n& IsolationForest ML"]
    ANALYTICS --> HMI["FastAPI SCADA HMI\n(Fault Injection + Live Cam)"]
```

## Verified Capabilities

- **Industrial Safety State Machine (`src/open_workcell/core/`)**: Enforces deterministic transitions (`INIT -> HOMING -> IDLE -> AUTO_RUN -> PAUSE / FAULT / E_STOP`) where `FAULT` and `E_STOP` require explicit `RESET` and `HOME` before restart.
- **Live OT Protocol Servers (`src/open_workcell/plc/`)**: Async **Modbus TCP** (`pymodbus`) and **OPC-UA** (`asyncua`) servers synchronized with conveyor speed, motor drive telemetry, part counters, diverter coils, and fault injection (`CONVEYOR_JAM`, `MOTOR_OVERHEAT`, `E_STOP_ACTIVE`).
- **6-DoF MuJoCo Digital Twin (`src/open_workcell/robotics/`)**: Procedurally authored via `mujoco.MjSpec` with world-frame damped least-squares Jacobian IK (`<= 5 mm` site accuracy) and phase-driven grasp/release routing into `good_bin` and `reject_bin`.
- **Overhead AOI & Closed-Loop Bridge (`src/open_workcell/vision/`)**: Pinhole camera calibration (`0.47-2.12 mm` localization error in gauntlet checks) and HSV/contour defect inspection (`PASS`, `REJECT_SCRATCH`, `REJECT_MISALIGNED`, `REJECT_MISSING_LABEL`).
- **Resilient IIoT, OEE & Predictive Maintenance (`src/open_workcell/iiot/`)**: Thread-safe SQLite store-and-forward edge buffer (zero message loss across simulated broker outages), live OEE + THB scrap/downtime cost calculation, and scikit-learn `IsolationForest` motor anomaly detection.
- **SCADA Web HMI & Sim2Real Perturbation Gauntlet (`src/open_workcell/ui/`, `scripts/gauntlet.py`)**: Live dashboard with fault injection, network-drop toggle, camera feed, and multi-tier perturbation stress verification (`T0`-`T3`).

## Quickstart

### Run All Automated Tests & Gauntlet Locally

```bash
python -m venv .venv
.venv/Scripts/activate  # or: source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests scripts
pytest -v
python scripts/gauntlet.py
```

### Run Full Stack with Docker Compose

```bash
docker compose up --build
```

Open `http://localhost:8000` for the live SCADA HMI.

## Repository Structure

```text
src/open_workcell/
  core/       # Pydantic domain models & safety state machine
  plc/        # Conveyor/motor simulator, Modbus TCP, and OPC-UA servers
  robotics/   # Procedural MuJoCo MjSpec workcell & 6-DoF Jacobian IK controller
  vision/     # Overhead camera calibration, OpenCV AOI, and PLC/robot bridge
  iiot/       # SQLite store-and-forward MQTT gateway, OEE, and IsolationForest
  ui/         # FastAPI SCADA API & single-page HMI dashboard
scripts/
  gauntlet.py     # T0-T3 perturbation & E-Stop recovery stress runner
  render_demo.py  # Generates docs/demo.gif from live MuJoCo + AOI rollouts
tests/            # Behavioral tests across all 6 subsystems
```
