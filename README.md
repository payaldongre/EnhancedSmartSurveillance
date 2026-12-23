# 🛡️ Intelligent Smart Surveillance System

An AI-powered real-time surveillance system with a live monitoring dashboard.

> **What it does:** detects and tracks people, classifies vehicles, reads number plates, analyses pose for falls/running/abnormal behaviour, flags weapons, detects intrusions in user-drawn virtual zones, handles low-light motion, and forwards events to a Command & Control (C2) system.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="top"></a>

## 🧭 Quick Navigation

- [Demo Preview](#demo-preview)
- [Features](#features)
- [System Requirements](#requirements)
- [Tech Stack](#tech-stack)
- [Project Structure](#structure)
- [Setup Guide — Anaconda](#setup-conda)
- [Setup Guide — No Anaconda (`venv`)](#setup-venv)
- [Run the Project](#run)
- [Use a Phone / IP Camera](#phone-camera)
- [Multiple Cameras](#multiple-cameras)
- [Detection Capabilities](#detection)
- [Configuration Variables](#configuration)
- [API Endpoints](#api)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Hosting & `.exe` Packaging](#deployment)
- [Future Scope](#future-scope)

---

<a id="demo-preview"></a>
## 📸 Demo Preview

### 🧠 Live AI Detection (Normal Activity)

[![Normal Activity](assets/demo1.png)](assets/demo1.png)

---

### 🏃 Behavior Detection (Running)

[![Running Detection](assets/demo2.png)](assets/demo2.png)

---

### 🔪 Weapon Detection Alert

[![Weapon Detection](assets/demo3.png)](assets/demo3.png)

---

### 📊 System Statistics Dashboard

[![System Stats](assets/stats1.png)](assets/stats1.png)

---

### ⚠️ Weapon Detection Logs

[![Weapon Logs](assets/stats2.png)](assets/stats2.png)

---

### 🤸 Behavior Analysis Panel

[![Behavior Analysis](assets/stats3.png)](assets/stats3.png)

---

### 🚨 Security Alerts Panel

[![Security Alerts](assets/stats4.png)](assets/stats4.png)

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="features"></a>
## 🚀 Features

| Area | What you get |
| ---- | ------------ |
| 🎥 **Live video** | Multi-camera MJPEG dashboard. Each camera runs its own full AI pipeline and has its own tab, stats, alerts and zones. |
| 🧍 **People** | YOLOv8 detection + ByteTrack persistent IDs. |
| 🤸 **Pose & behaviour** | MediaPipe Pose per tracked person: normal, abnormal, running, fall. |
| 🔪 **Weapons** | Custom YOLO weapon model auto-detected (or COCO fallback). Alerts need repeated confirmation next to a person. A phone wrongly labelled as a handgun is rejected. One physical weapon is counted once. |
| 🚗 **Vehicles** | Type + dominant colour using the tracker's existing boxes (no extra inference). |
| 🙂 **Faces** | OpenCV Haar cascade face count, optional privacy blur. |
| 🪪 **ANPR** | Number-plate localisation + OCR (easyocr or pytesseract, optional). |
| 🚧 **Virtual fence** | Draw polygon zones on the dashboard video. Intrusion, dwell and exit alerts. Zones belong to the camera they were drawn on. |
| 🌙 **Night vision** | Low-light enhancement (CLAHE + gamma) and frame-difference motion detection. |
| 🏃 **Speed** | Motion-based speed estimate, normalized against real elapsed time. |
| 🔗 **C2 integration** | Standard JSON event schema over HTTP webhook or MQTT. |
| 💾 **Storage** | Alerts, events, pose sequences and reports as JSON/JSONL under `data/`. |
| 🔄 **Camera recovery** | Dropped phone/IP/RTSP cameras reconnect automatically with backoff. |
| ⏱️ **Timing log** | Measured per-stage frame cost every 30 frames, plus CUDA memory use. |
| 📱 **Responsive UI** | Feed fits the screen on desktop, tablet and phone layouts. |

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="requirements"></a>
## 💻 System Requirements

### Smooth-running specifications

| Part | Minimum | Recommended (smooth) |
| ---- | ------- | -------------------- |
| **OS** | Windows 10 64-bit, macOS or Linux | Windows 11 64-bit (tested) |
| **CPU** | 4 cores | 8+ cores / 16 logical threads (tested on 16) |
| **RAM** | 8 GB | 16 GB |
| **GPU** | Not required (CPU-only works, lower FPS) | NVIDIA GPU with CUDA, 4 GB+ VRAM (tested: **RTX 3050 Laptop, 4 GB**) |
| **Disk** | ~8 GB free | ~12 GB free (CUDA PyTorch wheel alone is ~3.5 GB) |
| **Python** | 3.10 (required — do **not** use 3.13) | 3.10 |
| **Camera** | 1 webcam at 640×480 | 720p webcam or phone IP camera; IP/RTSP for remote cameras |
| **Browser** | Chrome, Edge or Firefox | Latest Chrome or Edge |

### What "smooth" looks like in practice

Measured on the tested machine (**RTX 3050 4 GB + CUDA 12.1 + 16-core CPU**, person in frame):

| Setup | Steady speed | Notes |
| ----- | ------------ | ----- |
| **1 camera, GPU** | ~23 fps (~43 ms/frame) | Smooth for live webcam view |
| **2 cameras, GPU** | ~19–20 fps each (~50–60 ms/frame) | Both pipelines run at the same time |
| **GPU memory used** | ~305 MB allocated / ~350 MB reserved for 2 cameras | 4 GB VRAM is enough |
| **Face detection pass** | ~25–30 ms every 8th frame | Fixed: OpenCV now uses the CPU thread pool and detects on a 320 px copy |
| **YOLO person tracking** | ~22–30 ms per pass | Runs every 2nd frame on GPU |
| **Weapon detection** | ~16–24 ms per pass | Runs every 4th frame on GPU |
| **MediaPipe pose** | ~20–30 ms per pass | CPU-only; runs every 2nd frame per person |

> **CPU-only note:** The app runs without a GPU, but expect roughly half the frame rate or less. For CPU-only use, keep **one camera** and use 640×480. MediaPipe Pose always runs on CPU, even with a GPU; YOLO tracking, weapon detection and OCR benefit from CUDA.

> **First few seconds:** FPS is lower during model loading and CUDA warm-up. The timing log and FPS settle after the first ~2–5 seconds.

### Tested environment (project `env`)

| Item | Version / value |
| ---- | --------------- |
| Python | 3.10.18 |
| PyTorch | 2.5.1+cu121 (CUDA build) |
| torchvision / torchaudio | 0.20.1+cu121 / 2.5.1+cu121 |
| Ultralytics | 8.0.196 |
| MediaPipe | 0.10.7 |
| OpenCV | opencv-contrib-python 4.8.1.78 |
| Flask | 2.3.3 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, driver with CUDA 12.1 support |

> Models are excluded from Git (`*.pt`) and downloaded automatically on first run, or supplied from `models/`.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="tech-stack"></a>
## 🧠 Tech Stack

- **Python 3.10**
- **Flask** — backend and API
- **OpenCV** — capture, drawing, Haar face cascade, plate cascade
- **Ultralytics YOLOv8** — person tracking (ByteTrack), weapon model, custom classes
- **MediaPipe** — pose estimation (CPU-only on Windows)
- **PyTorch** — CPU or CUDA build
- **NumPy, Pandas, Scikit-learn**
- **easyocr / pytesseract** — optional ANPR OCR backend
- **HTTP webhook / MQTT** — Command & Control integration
- **HTML, CSS, JavaScript** — dashboard frontend

---

<a id="structure"></a>
## 📁 Project Structure

```text
EnhancedSmartSurveillance/
│
├── app.py                    # Flask app, per-camera pipeline, APIs
├── cameras.py                # camera list — edit this to add/remove cameras
├── object_detector.py        # weapon / hazardous object detection
├── vehicle_detector.py       # vehicle type + colour
├── face_detector.py          # face detection (Haar, optional blur)
├── anpr.py                   # number-plate location + OCR
├── virtual_fence.py          # polygon zones, intrusion / dwell
├── night_vision.py           # low-light enhancement + motion
├── speed_estimator.py        # speed estimation
├── c2_integration.py         # webhook / MQTT event publishing
├── event_store.py            # alerts, events, reports persistence
├── label_generator.py        # dataset annotation helper
├── zones.json                # virtual fence zones (drawn from dashboard)
├── knife.yaml                # custom weapon dataset config
│
├── templates/
│   └── index.html            # dashboard
├── static/
├── assets/                   # demo & dashboard screenshots
├── models/                   # local model weights (not committed)
├── data/                     # runtime alerts/events/reports (not committed)
├── dataset/                  # training data (not committed)
├── tests/
│   └── test_capabilities.py
├── requirements.txt
├── setup.bat                 # Windows one-shot Anaconda setup helper
├── setup.sh                  # macOS/Linux setup helper
├── .gitignore
└── README.md
```

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="setup-conda"></a>
## ⚙️ Setup Guide — Anaconda (Recommended)

Use this if you already have **Anaconda** or **Miniconda** installed. Example path below is `D:\EnhancedSmartSurveillance` — replace it with your own folder.

### Setup checklist

- [ ] Anaconda / Miniconda installed
- [ ] Project downloaded or cloned
- [ ] `env` conda environment created with Python 3.10
- [ ] Dependencies installed from `requirements.txt`
- [ ] CUDA PyTorch installed (if you have an NVIDIA GPU)
- [ ] `python app.py` starts and prints `Inference device: GPU (CUDA)` (or CPU on a CPU-only machine)

### 1. Open Anaconda Prompt

On Windows, open **Anaconda Prompt**. On macOS/Linux, open a terminal where `conda` works.

### 2. Go to the project folder

Windows:

```bat
cd /d "D:\EnhancedSmartSurveillance"
```

macOS / Linux:

```bash
cd "/path/to/EnhancedSmartSurveillance"
```

### 3. Create the `env` environment (one time only)

Windows:

```bat
conda create --prefix "D:\EnhancedSmartSurveillance\env" python=3.10 -y
```

macOS / Linux:

```bash
conda create --prefix ./env python=3.10 -y
```

If the `env` folder already exists and works, skip this step.

### 4. Activate the environment

Windows:

```bat
conda activate "D:\EnhancedSmartSurveillance\env"
```

macOS / Linux:

```bash
conda activate ./env
```

You should see the environment name, e.g. `(env)` or `(D:\EnhancedSmartSurveillance\env)`, at the start of the prompt.

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Fast path on Windows:** `setup.bat` creates `./env`, activates it and installs `requirements.txt` in one go. It needs `conda` on PATH. The GPU step below is still separate.

### 6. Install CUDA PyTorch (only if you have an NVIDIA GPU)

`requirements.txt` installs the **CPU** build by default so the project runs everywhere. A GPU is strongly recommended for smooth video.

Check your GPU and driver:

```bash
nvidia-smi
```

Then replace the CPU wheels with the CUDA wheels. For CUDA 12.1 (tested):

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected example output: `2.5.1+cu121 True NVIDIA GeForce RTX 3050 Laptop GPU`.

> If your GPU is newer or your driver needs another CUDA build, use the matching wheel index from <https://pytorch.org/get-started/locally/>. The startup line in `app.py` tells you which device is active.

### 7. Run the app

```bat
cd /d "D:\EnhancedSmartSurveillance"
conda activate "D:\EnhancedSmartSurveillance\env"
python app.py
```

Open <http://localhost:5000> in your browser.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="setup-venv"></a>
## ⚙️ Setup Guide — Without Anaconda (`venv`)

Use this if you do not have Anaconda. You need **Python 3.10** installed from [python.org](https://www.python.org/downloads/) (avoid 3.13). On Windows, tick **“Add Python to PATH”** during install.

### Windows (Command Prompt or PowerShell)

**One-time setup:**

```bat
cd /d "D:\EnhancedSmartSurveillance"
py -3.10 -m venv env
env\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.10` is not found, use `python -m venv env` after checking `python --version` is 3.10.

**Every time you run the project:**

```bat
cd /d "D:\EnhancedSmartSurveillance"
env\Scripts\activate
python app.py
```

### macOS / Linux

**One-time setup:**

```bash
cd "/path/to/EnhancedSmartSurveillance"
python3.10 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Every time you run the project:**

```bash
cd "/path/to/EnhancedSmartSurveillance"
source env/bin/activate
python app.py
```

### GPU PyTorch (no Anaconda)

Inside the activated `venv`, run the same CUDA install command from the Anaconda guide:

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Then verify with `python -c "import torch; print(torch.cuda.is_available())"` and start `python app.py`.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="run"></a>
## ▶️ Run the Project

Once setup is complete, the app starting command is always the same:

```bat
cd /d "D:\EnhancedSmartSurveillance"
conda activate "D:\EnhancedSmartSurveillance\env"
python app.py
```

- With `venv`, replace the middle line with `env\Scripts\activate` on Windows or `source env/bin/activate` on macOS/Linux.
- Open <http://localhost:5000>.
- Keep the terminal open while the app runs. Press `Ctrl+C` in the terminal to stop it.
- Look at the startup line:
  - `Inference device: GPU (CUDA) | torch 2.5.1+cu121 | ...` — GPU is active.
  - `Inference device: CPU | torch 2.5.1+cpu` — CPU mode; install the CUDA build for better speed.

### Same network access (optional)

Other devices on the same Wi-Fi/LAN can open:

```text
http://<your-computer-ip>:5000
```

Example: `http://192.168.1.5:5000`. Allow Python through Windows Firewall if the page does not open from another device.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="phone-camera"></a>
## 📱 Using a Phone (or Video File) as a Camera

`source` in `cameras.py` accepts a device number, stream URL or video file.

1. Install a free IP-camera app on the phone (e.g. **IP Webcam** on Android) and start its server. It shows a URL like `http://192.168.1.50:8080`.
2. Phone and PC must be on the same Wi-Fi network.
3. Edit `cameras.py`:

```python
CAMERAS = [
    {"id": "phone", "source": "http://192.168.1.50:8080/video"},
]
```

4. Run `python app.py` and open the dashboard.

- **USB phone camera:** enable the app's USB/ADB mode and use its localhost URL.
- **RTSP camera:** `"source": "rtsp://user:pass@host:554/stream1"`.
- **Recorded file:** `"source": "C:/clips/demo.mp4"`.
- Phone URL not opening? Check that the phone and PC are on the same network, the IP-Webcam server is running, and Windows Firewall allows the app/network.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="multiple-cameras"></a>
## 🎥 Multiple Cameras

Edit the `CAMERAS` list in **`cameras.py`**, save, and run `python app.py` again. No extra commands are needed.

```python
# cameras.py
CAMERAS = [
    {"id": "Cam_1", "source": 0, "width": 640, "height": 480},        # laptop webcam
    {"id": "phone", "source": "http://192.168.1.50:8080/video"},      # phone camera
]
```

- The **first** entry is the primary camera; it feeds `/video_feed` and the default dashboard view.
- **Every** entry runs its own full AI pipeline: separate YOLO/MediaPipe instances, trackers, stats, alerts and virtual-fence zones. Click a camera tab to switch the feed.
- `source` accepts a device index (`0`, `1`, …), an HTTP/RTSP URL or a video-file path. `width`/`height` are optional per camera.
- **Automatic reconnect:** if a feed drops (phone screen off, Wi-Fi drop, RTSP timeout), the grabber reopens it with backoff (1 s, doubling up to 10 s). URL sources also retry with FFMPEG, and opening a URL has an 8 s timeout. `GET /api/cameras` reports `status` and actual `resolution`; the dashboard shows both.
- **Load scales with camera count.** Each camera runs its own models. On a CPU-only machine, use one camera. With an NVIDIA GPU, two cameras measured ~19–20 fps each on the tested machine.
- `CAMERA_SOURCES` (comma-separated `id=source`) and `CAMERA_ID` / `CAMERA_INDEX` are fallback options when `cameras.py` has no entries.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="detection"></a>
## 🎯 Detection Capabilities

<details>
<summary><b>🧍 Human Detection & 🤸 Behaviour Analysis</b> (click to expand)</summary>

- YOLOv8 person detection with ByteTrack persistent IDs.
- MediaPipe Pose landmarks are analysed per tracked person, so one person's movement does not affect another person.
- Behaviour classes: **normal**, **abnormal**, **running**, **fall**.
- Running detection uses both normalized movement and estimated speed, with hysteresis to reduce flicker.
- The yellow pose landmark dots on the face are intentionally not drawn; body landmarks remain.
</details>

<details>
<summary><b>🔪 Weapon / Hazardous Object Detection</b> (click to expand)</summary>

- **Custom weapon model:** drop weights at `models/weapons/best.pt`, `models/best.pt`, `best.pt` or `runs/detect/train/weights/best.pt`, or set `WEAPON_MODEL_PATH`. The startup log states which model and classes are used.
- **Stock fallback:** COCO classes **knife** and **baseball bat** (bottle/scissors were removed after pen/folded-paper false alerts).
- **Confirmation:** a weapon must be detected in several consecutive passes near the same tracked person (`WEAPON_CONFIRM_HITS`, default `3`).
- **Phone false-positive guard:** gun-like classes (`handgun`, `pistol`, `gun`, `rifle`, `shotgun`) are rejected when they overlap the COCO `cell phone` box from the person tracker.
- **Higher gun thresholds:** `handgun` and `rifle` need `0.68` confidence by default; override with `HAZARDOUS_CONF_HANDGUN` / `HAZARDOUS_CONF_RIFLE`.
- **No double counting:** overlapping boxes on one weapon are merged, alerts are tracked per person, and the same weapon position is not counted again while it is active.
- **Train your own:** use `label_generator.py` and `knife.yaml` with `dataset/images/{train,val,test}` and `dataset/labels/{train,val,test}`.
- Detection under heavy hand occlusion is a known limitation of general pretrained models; tune `HAZARDOUS_CONF_THRESHOLD` if needed.
</details>

<details>
<summary><b>🚗 Vehicles, 🙂 Faces, 🪪 ANPR</b> (click to expand)</summary>

- **Vehicles:** reuses the person tracker's YOLO boxes (no extra inference). Classifies type (car, truck, bus, motorcycle, bicycle) and dominant colour. Counts are de-duplicated per track ID.
- **Faces:** OpenCV's bundled Haar cascades (no extra download). Detection runs on a downscaled gray copy; boxes are scaled back to full resolution. Optional privacy blur with `FACE_PRIVACY_BLUR=1`. Only the face count is stored/forwarded.
- **ANPR:** locates the plate inside a vehicle box (plate cascade + shape fallback) and reads it with easyocr or pytesseract. Each vehicle track is attempted once; the same plate does not re-alert unless it changes. Without an OCR backend, ANPR reports unavailable and the rest of the system keeps running.
- Install easyocr carefully:

  ```bash
  pip install easyocr "numpy<2"
  pip uninstall -y opencv-python-headless opencv-contrib-python
  pip install "opencv-contrib-python==4.8.1.78"
  ```

  easyocr pulls in `opencv-python-headless`, which conflicts with `opencv-contrib-python`.
</details>

<details>
<summary><b>🚧 Virtual Fence, 🌙 Night Vision, 🏃 Speed, 🔗 C2</b> (click to expand)</summary>

- **Virtual fence:** draw a polygon on the selected camera's dashboard video using **Draw Zone**, then **Save**. Zones are stored in `zones.json` in normalised 0–1 coordinates and tagged with the camera ID. People and vehicles raise **intrusion**, **dwell** and **exit** events. Zones can be added/removed through the API too.
- **Night vision:** estimates brightness every frame and switches to night mode below the threshold. In night mode it applies CLAHE + gamma and runs frame-difference motion detection, independent of YOLO.
- **Speed:** estimates speed from tracked motion with pose/bbox normalization and temporal smoothing, using real elapsed time so it stays stable when FPS changes.
- **C2 integration:** alerts are normalised to schema `smart-surveillance.event/1.0` with severity, delivered via HTTP webhook (`C2_WEBHOOK_URL`, optional `C2_API_KEY`) and/or MQTT (`C2_MQTT_HOST`). Publishing is queued asynchronously with retries. Dashboard shows sent/queued/failed counts.
</details>

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="configuration"></a>
## ⚙️ Configuration (Environment Variables)

All settings are optional; defaults work out of the box. Cameras are configured in **`cameras.py`**. The camera variables in the table are only fallbacks when `cameras.py` defines no cameras.

<details>
<summary><b>Click to expand the full configuration table</b></summary>

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `CAMERA_ID` | `Cam_1` | Fallback camera ID for alerts / C2 events |
| `CAMERA_INDEX` | `0` | Fallback camera device index, file path or stream URL |
| `CAMERA_SOURCES` | — | Fallback camera list (`id=source`, comma-separated) |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `1280` / `720` | Default capture size; overridden per camera in `cameras.py` |
| `MAX_PROCESS_WIDTH` | `640` | Downscale width for processing/streaming large frames |
| `JPEG_QUALITY` | `70` | MJPEG stream JPEG quality (lower = smaller/faster) |
| `PERSON_MODEL` | `yolov8n.pt` | YOLO model for person tracking (faster than `yolov8s.pt` on CPU) |
| `PERSON_IMGSZ` | `320` | Person YOLO inference size |
| `PERSON_TRACK_EVERY_N_FRAMES` | `2` | Run person tracking every N frames |
| `POSE_EVERY_N_FRAMES` | `2` | Run MediaPipe pose every N frames |
| `OBJECT_DETECT_EVERY_N_FRAMES` | `4` | Run weapon/object detection every N frames |
| `FACE_DETECT_EVERY_N_FRAMES` | `8` | Run face detection every N frames |
| `FACE_DETECT_MAX_WIDTH` | `320` | Max gray-frame width used by Haar face detection |
| `HAZARDOUS_CONF_THRESHOLD` | `0.55` | Base confidence to flag a hazardous object |
| `HAZARDOUS_CONF_HANDGUN` / `HAZARDOUS_CONF_RIFLE` | `0.68` | Per-class confidence floors for gun classes |
| `HAZARDOUS_LABELS` | auto | Override hazardous class names, e.g. `knife,handgun` |
| `WEAPON_MODEL_PATH` | auto-detected | Path to a custom weapon `best.pt` |
| `WEAPON_CONFIRM_HITS` | `3` | Consecutive passes needed before a weapon alert |
| `WEAPON_CANDIDATE_MAX_GAP` | `1.5` | Max seconds between weapon confirmation passes |
| `WEAPON_DUPLICATE_RADIUS` | `90` | Pixel radius for treating alerts as the same weapon |
| `ENABLE_VEHICLE_DETECTION` | `1` | Toggle vehicle detection/classification |
| `ENABLE_FACE_DETECTION` | `1` | Toggle face detection |
| `FACE_PRIVACY_BLUR` | `0` | Pixelate detected faces |
| `ENABLE_ANPR` | `1` | Toggle number-plate recognition |
| `ANPR_EVERY_N_FRAMES` | `15` | ANPR cadence for vehicles without a stable track |
| `ANPR_MAX_NEW_PER_FRAME` | `1` | Max new vehicles OCR'd per frame |
| `ENABLE_VIRTUAL_FENCE` | `1` | Toggle zone intrusion detection |
| `ZONES_CONFIG` | `zones.json` | Zone definition file |
| `ENABLE_NIGHT_VISION` | `1` | Toggle low-light enhancement + motion detection |
| `C2_ENABLED` | auto | Force-enable C2 (auto-on when webhook URL is set) |
| `C2_WEBHOOK_URL` | — | C2 HTTP endpoint |
| `C2_API_KEY` | — | Bearer token for the webhook |
| `C2_SOURCE_ID` | `site-1` | Site ID in events |
| `C2_MQTT_HOST` / `C2_MQTT_PORT` | — / `1883` | Optional MQTT broker |

</details>

> **OpenCV CPU threads:** `app.py` sets OpenCV to use the available CPU cores for the face-detection pass. This does not reserve cores — the operating system shares CPU normally, and OpenCV is only busy during that short pass. Two camera pipelines share the same CPU/GPU.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="api"></a>
## 📡 API Endpoints

<details>
<summary><b>Click to expand endpoint list</b></summary>

| Endpoint | Description |
| -------- | ----------- |
| `/` | Dashboard |
| `/video_feed` | Live video stream (primary camera) |
| `/video_feed/<camera_id>` | Live stream for one camera |
| `/api/cameras` | Configured cameras + status |
| `/api/stats` | System statistics (optional `?camera=<id>`) |
| `/api/alerts` | Recent alerts |
| `/api/weapon_detections` | Weapon alerts |
| `/api/behavior_history` | Behaviour history (`?camera=<id>`) |
| `/api/test_alert` | Trigger a test alert |
| `/api/clear_alerts` | Reset alerts and per-camera state (POST) |
| `/api/detections` | Combined snapshot of every detector (`?camera=<id>`) |
| `/api/vehicles` | Vehicle stats |
| `/api/faces` | Face stats |
| `/api/anpr` | Number-plate reads |
| `/api/zones` | List (GET) / add (POST) virtual fence zones |
| `/api/zones/<name>` | Delete a zone (DELETE, `?camera=<id>`) |
| `/api/c2/status` | C2 integration status |
| `/api/c2/test` | Send a test C2 event (POST) |
| `/api/report` | Build and save a full snapshot report |

</details>

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="testing"></a>
## 🧪 Testing

Manual checks after starting the app:

- Move quickly in front of the camera → **Running Detected**
- Simulate a fall → **Fall Detected**
- Hold an object in your hand → weapon alert after confirmation
- Hold a printed/on-screen number plate up to the camera (with an OCR backend) → plate read
- Walk through a drawn zone → **Intrusion Detected**
- Dim the lights → **Night Mode** + **Night-time Movement**

API smoke checks:

```bash
curl http://localhost:5000/api/detections
curl http://localhost:5000/api/c2/status
```

Saved output goes to `data/alerts/alerts.jsonl`, `data/events/events.jsonl` and `data/reports/`.

### Automated checks

The test suite runs with only the standard library and stubs missing CV packages automatically:

```bash
python -m unittest discover -s tests -v
```

It covers the C2 event schema and webhook delivery, alert/event/report storage, virtual-fence states and zone validation, stock vs custom weapon class handling, and dashboard/API consistency.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="troubleshooting"></a>
## 🛠️ Troubleshooting

<details open>
<summary><b>Lag / low FPS — read the timing log first</b></summary>

Every 30 frames `app.py` prints measured stage costs, for example:

```text
[Timing Cam_1] avg/frame over 30 frames: total=51ms (throughput ~19.6 fps) | people=1 poses=1 | night_vision=2.6ms person_tracking=14.2ms object_detection=5.6ms vehicle=0.2ms anpr=0.0ms face=6.1ms pose=13.8ms | other=8.4ms
[GPU] torch.cuda allocated=305MB reserved=348MB (non-zero / growing means this run really is inferring on CUDA)
```

- `total` is the whole frame; `other` covers drawing and JPEG encoding.
- If the `[GPU]` line stays at `0 MB`, YOLO is running on CPU. Check the startup line and install the CUDA PyTorch build.
- MediaPipe pose is CPU-only and grows with the number of people in frame. Use `POSE_EVERY_N_FRAMES=3` only if pose appears as the largest stage in your log.
- Other tuning knobs: `PERSON_TRACK_EVERY_N_FRAMES`, `OBJECT_DETECT_EVERY_N_FRAMES`, `MAX_PROCESS_WIDTH`, `JPEG_QUALITY`.
- Close other apps that use the camera or heavy GPU/CPU.
- First 2–5 seconds are slower due to model/CUDA warm-up.
- For CPU-only machines, keep one camera and 640×480.

</details>

<details>
<summary><b>Restore OpenCV single-install error</b></summary>

Error: `AttributeError: module 'cv2' has no attribute 'setNumThreads'`

`mediapipe` uses **opencv-contrib-python**. Installing `opencv-python` or `opencv-python-headless` alongside it breaks `cv2`. In the activated environment:

```bash
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
pip install "opencv-contrib-python==4.8.1.78"
python -c "import cv2; cv2.setNumThreads(0); print('cv2 OK', cv2.__version__)"
```

Then start `python app.py` again. Never install two OpenCV distributions in the same environment.

</details>

<details>
<summary><b>pip build errors / wrong Python version</b></summary>

Run `python --version`. The environment must be **Python 3.10**. Some pinned packages have no wheels for 3.12/3.13, so pip tries to build from source and fails. Recreate the environment with Python 3.10.

</details>

<details>
<summary><b>Startup says CPU even though I have an NVIDIA GPU</b></summary>

The Python in the active environment has a CPU-only PyTorch build. Activate the correct environment and install the CUDA wheels as shown in the setup guide. Check with:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Also make sure the terminal was opened with the environment that has the CUDA build.

</details>

<details>
<summary><b>Camera or phone feed does not open</b></summary>

- Another app may be using the webcam — close it.
- For a phone camera, check same Wi-Fi, correct URL (`http://<phone-ip>:8080/video`), and that IP Webcam is running.
- Check `GET /api/cameras` for `status` and `error: ...`.
- If other devices cannot open the dashboard, allow Python through Windows Firewall or check that port 5000 is free.

</details>

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="deployment"></a>
## 📦 Hosting & `.exe` Packaging

Short answer: **both are possible**, with some limits.

### Host it for plug-and-play use

- **LAN / single PC hosting:** the app already listens on `0.0.0.0:5000`. Run it on a machine connected to the cameras; other devices on the same network open `http://<host-ip>:5000`. IP/RTSP cameras work over the network; a USB webcam must be attached to the host machine.
- **Better than the Flask dev server:** run the Flask app with **Waitress** (Windows) or **Gunicorn** (Linux) and put it behind a reverse proxy (Caddy/Nginx) for HTTPS.
- **Internet hosting:** do **not** expose the Flask dev server directly. Add a login/auth layer first (the dashboard currently has no login), use HTTPS, and restrict firewall rules. A cloud GPU VM is needed for smooth inference. MJPEG video needs a stable connection.
- **Camera access:** a cloud server cannot see a USB webcam on your laptop unless you stream it to the server (phone IP camera, RTSP, or a tunnel).

### Give it as a `.exe`

- **Possible, but heavy.** PyInstaller or Nuitka can package a Python app, but this project includes PyTorch, CUDA libraries, MediaPipe, OpenCV and YOLO weights. A GPU build can be several GB.
- **Recommended build style:** a **one-folder** build (not one-file), bundling `templates/`, `zones.json`, `models/` and `assets/`. Hidden imports for `ultralytics` and `mediapipe` usually need extra PyInstaller flags.
- **GPU build caveat:** the target PC needs a compatible NVIDIA driver; bundling CUDA DLLs makes the package very large. A CPU build is smaller but slower.
- **Simpler plug-and-play alternative:** ship the project folder with a prepared environment (or a setup script) and a `run.bat` that activates the environment and starts `app.py`. This is more reliable than a single `.exe` for this stack.
- Windows may show a SmartScreen warning for unsigned `.exe` files.

> A packaging script is not included yet. It can be added as a separate step if needed.

<p align="right"><a href="#top">↑ Back to top</a></p>

---

<a id="future-scope"></a>
## 📌 Future Scope

- ESP32-CAM integration
- Cloud deployment
- SMS / Email alerts (beyond webhook/MQTT C2)
- Database integration (beyond file storage)
- More weapon classes by extending `knife.yaml` with annotated data

---

## 👩‍💻 Contributors

- Payal Dongre
- Priyanka Jadhav

---

## 🏁 Summary

A real-time intelligent surveillance system that combines object detection, pose estimation, behaviour analysis and motion tracking into one dashboard.

> Note: Large files, model weights, datasets, runtime data and environment folders are excluded with `.gitignore`.

<p align="right"><a href="#top">↑ Back to top</a></p>
