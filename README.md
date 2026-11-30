# Pi-Vision

Pose detection and Pi-local person tracking for the TALOS arms. One copy runs on each
Raspberry Pi, next to Operator, Cam Streamer and MediaMTX:

1. It reads the camera's RTSP stream from MediaMTX.
2. It runs a YOLO11 pose model (ONNX Runtime) on the newest frame and turns each person
   into a head aim point.
3. It publishes those observations over HTTP for Commander.
4. When Commander grants it a control lease, it moves the arm to keep the person framed.
   It is the only TCP client of Operator (`127.0.0.1:61616`), so Commander sends its
   manual commands through Pi-Vision too.

## Running it

### On the Pis (normal use)

[Gaia](https://github.com/talos-rit/gaia) builds Pi-Vision into the `vision` container
and deploys it. The container runs:

```bash
python main.py --model /opt/talos/model.onnx --port 5051 --edge-control --processing-width 640
```

The model, extra arguments and environment variables come from `gaia.config.yaml`. To
try a change on a Pi, point Gaia's vision source at your working copy and deploy. Don't
run a second copy by hand: Operator accepts one client.

### Locally

Pi-Vision runs on any machine with Python 3.11+ and a camera. Without a control flag it
never connects to Operator, so this is safe anywhere:

```bash
uv venv && uv pip install -r requirements.txt     # or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py --camera 0 --model yolo11n-pose-320.onnx
```

Then open <http://localhost:5050>. `--camera` takes a device index or an RTSP URL.

### Modes

| Flag | Operator connection | Who moves the arm |
| --- | --- | --- |
| *(none)* | none | Nobody. Perception and dashboard only. |
| `--edge-control` | yes | Pi-Vision, while Commander holds a lease. Commander's manual commands go through Pi-Vision. This is what Gaia runs. |
| `--standalone-control` | yes | Pi-Vision, via the dashboard's buttons. Legacy; for testing without Commander. `--auto-start` starts tracking at launch. |

## How tracking works

Threads, in `main.py`:

- **Capture** keeps only the newest frame. Nothing queues.
- **Inference** takes each new frame at most once, at no more than `--inference-fps`.
  If a newer frame has arrived by the time inference finishes, optical flow
  (`motion_compensation.py`) shifts the detections onto it. Results go to the
  perception store and the controller.
- **Motion service** (60 Hz) expires the lease and refreshes or stops the current jog.
  Stopping never waits on inference.

The controller (`controller.py`) works on one observation at a time:

- It keeps following the same person if they're within 140 px of where they were,
  otherwise it picks the first detection.
- The *centering box* is `acceptable_ratio` of the frame, centered horizontally and on
  the eye line at one third of the height. A person inside it means no motion.
- Outside it, the controller picks the axis with the larger normalized error: base for
  horizontal; for vertical, the first enabled axis not at a limit, in the order elbow,
  shoulder, polar up/down (`vertical_axes.py`). Commander chooses which are enabled.
- It sends a *tracking jog* (direction plus a 10–200 ms serial interval; bigger error
  means faster), and the motion service re-sends it every 150 ms. Operator's own 500 ms
  watchdog stops the arm if those stop arriving.

Motion stops when the person is centered or lost, the frame is older than
`max_observation_age + 0.3 s`, Operator disconnects or reports a fault, Operator rejects
a command, tracking is disabled, the lease expires, or perception is paused.

**Joint limits.** Base is limited to −5000..5000 counts, and Commander can send elbow,
shoulder and pitch limits. They are enforced only while Operator's telemetry is fresh
(`TELEMETRY_TIMEOUT`); without telemetry, tracking still runs and relies on the arm's
own limits.

**Faults.** Lines from Operator containing `IMPACT`, `DISABLED`, `FAULT`, `ERROR` or
`NOT FOUND` latch a fault, as do similar lines after `ACL RX:` in
`/etc/talos/logs/operator.log` (for older Operator builds). A latched fault blocks
tracking until an explicit enable-control command clears it.

## HTTP API

### For Commander (`/api/v1`)

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/observations` | Latest frame's detections: sequence, session ID, size, boxes, aim points, keypoints, inference time and age. |
| `PUT /api/v1/perception` | `{"enabled": false}` pauses inference and revokes the lease. |
| `GET /api/v1/control/status` | Lease owner and time left, tracking state, Operator connection, fault, joint counts, controller profile, command receipts. |
| `PUT /api/v1/control/lease` | Arm, renew or release tracking (below). |
| `PUT /api/v1/control/tuning` | `{"owner", "acceptable_ratio"}`: resize the centering box (0.05–0.8) without re-arming. |
| `POST /api/v1/control/commands` | `{"command", "payload_hex"}`: one manual ICD command (below). |

The `/control` endpoints return 409 unless Pi-Vision runs with `--edge-control`.

**The lease.** `owner` is any 8–128 character token identifying one Commander.

- **Arm:** `{"owner", "enabled": true}`, plus optionally `speed_percent` (1–100,
  default 20), `max_observation_age_s` (0.05–1.0, default 0.35), `acceptable_ratio`,
  `vertical_axes` (`{"elbow", "shoulder", "polar_vertical"}` booleans) and
  `elbow_limits` / `shoulder_limits` / `pitch_limits` (`[min, max]` or `null`). Speed,
  observation age and ratio apply only when nobody holds the lease. Arming fails with 409
  if Operator is disconnected, a fault is latched, or Operator rejects enable-control or
  the speed.
- **Renew:** the same body with `"renew": true`, more often than every 1.5 s. A renewal
  never revives a lease that has expired or whose tracking stopped; Commander must
  re-arm explicitly.
- **Release:** `{"owner", "enabled": false}`.

While one Commander holds the lease, any other gets 409.

**Manual commands** are limited to the ICD commands Operator implements, each with its
exact payload length: handshake (0), discrete polar pan (1), home (2), continuous polar
pan start (3) and stop (4), and the hardware operations (8) joint jog, stop joint, joint
move, enable control and speed. While a lease is held, only handshake, stop, stop joint
and home are accepted; the last three revoke the lease. A 200 means Operator was
sent the packet, not that the arm moved.

`GET /api/status` (dashboard data) includes the lease status as `edge_control`.
Operator's `PROFILE native|esp-one-axis` line is relayed as `controller_profile`;
Commander refuses to move an arm whose profile doesn't match its settings.

### Dashboard

`GET /` is a diagnostic page with the annotated video (`/video_feed`), status and pose
tuning. Its tracking, home, enable-control and speed buttons only work with
`--standalone-control`; stop always works.

## Configuration

Command-line flags (`python main.py --help`):

| Flag | Default | |
| --- | --- | --- |
| `--camera` | `$CAMERA_SOURCE` or `rtsp://localhost:8554/camera` | RTSP URL or device index. |
| `--capture-backend` | `$CAMERA_BACKEND` or `opencv` | `ffmpeg-hardware` decodes RTSP with the Pi's `h264_v4l2m2m` via system FFmpeg. |
| `--model` | `$POSE_MODEL` or `yolo11n-pose-320.onnx` | Pose model with a fixed `[1,3,H,W]` input. |
| `--inference-fps` | `$INFERENCE_FPS` or 0 | Inference cap; 0 is unlimited. Video is unaffected. |
| `--processing-width` | 0 | Downscale frames before inference and overlays; 0 keeps full size. |
| `--host`, `--port` | `0.0.0.0`, `$WEB_PORT` or 5050 | HTTP server. `--host ::` listens on IPv4 and IPv6. |
| `--operator-host`, `--operator-port` | `127.0.0.1`, 61616 | Operator's ICD socket. |

Environment variables (`config.py`, `pose.py`, `capture.py`):

| Variable | Default | |
| --- | --- | --- |
| `POSE_THREADS` | 4 | ONNX Runtime threads. Gaia uses 2 on a Pi 4. |
| `POSE_SPINNING` | 0 | ONNX Runtime thread spinning. |
| `DEFAULT_SPEED` | 20 | Tracking speed (%) until Commander sets one. |
| `DEADBAND_RATIO` | 0.25 | Initial centering box size. |
| `MAX_OBSERVATION_AGE` | 0.35 | Seconds; frames older than this plus 0.3 s never move the arm. |
| `TELEMETRY_TIMEOUT` | 1.25 | Seconds; older joint counts aren't used for limits. |
| `PITCH_MIN_COUNT`, `PITCH_MAX_COUNT` | unset | Optional wrist-pitch limits. Both must be set. |
| `CONTROL_RATE_HZ` | 60 | Motion service rate. |
| `TARGET_LOST_TIMEOUT` | 0.35 | Seconds a lost person is still reported as "holding" rather than "searching". |
| `CAPTURE_WIDTH`, `CAPTURE_HEIGHT`, `FFMPEG_BINARY` | 640, 480, `ffmpeg` | `ffmpeg-hardware` backend only. |

`config.py` also reads `CONF_THRESHOLD`, `INFERENCE_WIDTH`, `INFERENCE_HEIGHT`,
`ALLOW_DETECTOR_FALLBACK`, `SETTLE_TIME`, `MIN_PULSE`, `MIN_PITCH_PULSE`,
`MAX_BASE_PULSE` and `MAX_PITCH_PULSE`, but none of them change what `main.py` does:
confidence comes from the dashboard's pose tuning, the input size from the model, and
the pulse settings only matter to the old pulse mode, which `main.py` no longer uses.

## Development

```bash
uv venv && uv pip install -r requirements-dev.txt   # or pip install -r requirements-dev.txt
.venv/bin/pytest            # tests
.venv/bin/ruff check .      # lint
```

CI (`.github/workflows/ci.yml`) runs both, plus an import check, on Python 3.11 (what
the container uses) and 3.13 for every pull request.

The tests use a fake Operator (`fakes.py`) and need no camera, Pi or arm. They cover
the controller's direction, stop and limit rules, the lease and manual-command rules,
the HTTP API, ICD packet bytes and telemetry/ACK/fault parsing (including over a real
socket), the fault log, inference pacing, motion compensation and a pose-model smoke
test. They don't cover camera capture, real Operator behavior, or how well tracking
works on the arm. That still needs a supervised test on hardware.

### Layout

| File | |
| --- | --- |
| `main.py` | Entry point: camera, inference and motion threads, flags. |
| `pose.py` | Production pose detector. |
| `controller.py`, `vertical_axes.py` | Tracking decisions. |
| `control_api.py` | Commander's lease and manual-command allowlist. |
| `operator_client.py`, `operator_faults.py` | Operator ICD client, telemetry and fault detection. |
| `web_server.py` | HTTP API and dashboard. |
| `perception.py`, `motion_compensation.py`, `inference_rate.py`, `capture.py` | Observation store, optical-flow alignment, pacing, FFmpeg capture. |
| `detector.py` | The `Detection` type, plus an older YOLO/HOG person detector used only by `expression_dashboard.py`. |
| `expression_dashboard.py`, `identity.py` | Standalone experiments; not used by `main.py`. |
| `tools/operator_reset.py` | Manual diagnostic. **It talks to Operator directly and can move the arm.** |
