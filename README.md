# open-workcell (v2)

Coupled **500 Hz MuJoCo 3D physics** + **bidirectional Industrial PLC / IIoT** (`Modbus TCP`, `OPC-UA`, `MQTT` + SQLite WAL Store-and-Forward) + **OpenCV AOI** + **ISA-101 SCADA Web HMI** & **MuJoCo Studio**.

> **Status:** v2 clean rebuild in progress under protected `main` (`pstack` PR-1 through PR-7).

## Quick Check

```bash
workcell doctor --json
pytest -v
```
