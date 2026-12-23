from flask import Flask, Response, render_template, jsonify, request
from ultralytics import YOLO
import mediapipe as mp
import threading
import time
import numpy as np
from datetime import datetime
import json
import os
from collections import deque, defaultdict
import math
from mediapipe.framework.formats import landmark_pb2
from speed_estimator import process_person_detections
import cv2
import torch
from ultralytics.nn.tasks import DetectionModel
import traceback
import sys

from object_detector import ObjectDetector, find_weapon_model
from vehicle_detector import VehicleDetector
from face_detector import FaceDetector
from anpr import ANPRReader
from virtual_fence import VirtualFence
from night_vision import NightVision
from c2_integration import C2Client, build_event
from event_store import EventStore
from cameras import CAMERAS

torch.serialization.add_safe_globals([DetectionModel])

# Ultralytics leaves OpenCV using 1 thread on this setup, which made Haar face
# detection take ~400 ms per pass instead of ~25 ms. Restore the CPU pool.
try:
    cv2.setNumThreads(max(1, os.cpu_count() or 4))
except Exception:
    pass

# ------------------------------------------------------
# Config (tunable)
# ------------------------------------------------------
# Lag fixes: yolov8n is ~2.5x faster than yolov8s on CPU; tracking, pose and
# weapon passes are throttled to different cadences; large frames are
# downscaled before processing/streaming. All are env-overridable.
PERSON_MODEL = os.environ.get("PERSON_MODEL", "yolov8n.pt")
PERSON_IMGSZ = int(os.environ.get("PERSON_IMGSZ", "320"))
PERSON_TRACKER = "bytetrack.yaml"

PERSON_TRACK_EVERY_N_FRAMES = max(
    1, int(os.environ.get("PERSON_TRACK_EVERY_N_FRAMES", "2")))
POSE_EVERY_N_FRAMES = max(
    1, int(os.environ.get("POSE_EVERY_N_FRAMES", "2")))
OBJECT_DETECT_EVERY_N_FRAMES = max(
    1, int(os.environ.get("OBJECT_DETECT_EVERY_N_FRAMES", "4")))
POSE_ROI_MAX_DIM = 256
MAX_PROCESS_WIDTH = int(os.environ.get("MAX_PROCESS_WIDTH", "640"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "70"))

RUNNING_SPEED_FRACTION = 0.20
RUNNING_MOVEMENT_THRESHOLD = 0.06
RUNNING_DETECTION_FRAMES = 15
RUNNING_CONFIRM_COUNT = 10
RUNNING_HYSTERESIS_COUNT = 8
DEBUG_RUNNING_LOG = False
RUNNING_TORSO_SPEED = 0.6
EMA_ALPHA = 0.6

# Weapon confirmation (false-positive fix): a hazardous object must be seen in
# several consecutive detection passes, close to a tracked person, before it
# raises an alert. A pen or folded paper classified as "knife" flickers between
# classes/frames; a real weapon is consistently detected.
WEAPON_DETECTION_CONFIDENCE = 0.5
WEAPON_PROXIMITY_THRESHOLD = 200
WEAPON_CONFIRM_HITS = int(os.environ.get("WEAPON_CONFIRM_HITS", "3"))
WEAPON_CANDIDATE_MAX_GAP = float(os.environ.get("WEAPON_CANDIDATE_MAX_GAP", "1.5"))
WEAPON_ALERT_TIMEOUT = 6.0
# Same-weapon double-count fix: overlapping boxes are merged, alerts are keyed
# per person track, and the same weapon position is not counted again while it
# stays within WEAPON_DUPLICATE_RADIUS px during the alert window.
WEAPON_DEDUPE_IOU = 0.4
WEAPON_DUPLICATE_RADIUS = float(
    os.environ.get("WEAPON_DUPLICATE_RADIUS", "90"))
# The weapon model often calls a mobile phone "handgun". These labels are
# checked against the COCO "cell phone" boxes from the person tracker.
GUN_LABELS = ("handgun", "pistol", "gun", "rifle", "shotgun")


# ------------------------------------------------------
# Feature toggles for the added capabilities (env-overridable).
# ------------------------------------------------------
def _env_flag(name, default=True):
    """Read a boolean toggle from the environment (falls back to `default`)."""
    return os.environ.get(name, "1" if default else "0").strip().lower() in (
        "1", "true", "yes", "on")


ENABLE_VEHICLE_DETECTION = _env_flag("ENABLE_VEHICLE_DETECTION", True)
ENABLE_FACE_DETECTION = _env_flag("ENABLE_FACE_DETECTION", True)
ENABLE_ANPR = _env_flag("ENABLE_ANPR", True)
ENABLE_VIRTUAL_FENCE = _env_flag("ENABLE_VIRTUAL_FENCE", True)
ENABLE_NIGHT_VISION = _env_flag("ENABLE_NIGHT_VISION", True)
FACE_PRIVACY_BLUR = _env_flag("FACE_PRIVACY_BLUR", False)
ALERT_ON_NEW_VEHICLE = _env_flag("ALERT_ON_NEW_VEHICLE", False)

FACE_DETECT_EVERY_N_FRAMES = int(os.environ.get("FACE_DETECT_EVERY_N_FRAMES", "8"))
ANPR_EVERY_N_FRAMES = int(os.environ.get("ANPR_EVERY_N_FRAMES", "15"))
ANPR_MAX_NEW_PER_FRAME = int(os.environ.get("ANPR_MAX_NEW_PER_FRAME", "1"))

DEFAULT_CAMERA_WIDTH = int(os.environ.get("CAMERA_WIDTH", "1280"))
DEFAULT_CAMERA_HEIGHT = int(os.environ.get("CAMERA_HEIGHT", "720"))


def _camera_entries_from_env():
    """Build the fallback camera list from CAMERA_SOURCES / CAMERA_INDEX."""
    entries = []
    sources = os.environ.get("CAMERA_SOURCES", "").strip()
    if sources:
        for token in sources.split(","):
            token = token.strip()
            if not token:
                continue
            if "=" in token:
                cid, src = token.split("=", 1)
                cid, src = cid.strip(), src.strip()
            else:
                cid, src = "", token
            entries.append({"id": cid or f"Cam_{len(entries) + 1}", "source": src})
    if not entries:
        entries.append({"id": os.environ.get("CAMERA_ID", "Cam_1"),
                        "source": os.environ.get("CAMERA_INDEX", "0")})
    return entries


def _camera_entries():
    """Resolve every camera to a dict of id/source/width/height."""
    raw = list(CAMERAS) if CAMERAS else _camera_entries_from_env()
    entries = []
    for cam in raw:
        if not isinstance(cam, dict) or "source" not in cam:
            continue
        entries.append({
            "id": str(cam.get("id") or f"Cam_{len(entries) + 1}"),
            "source": cam["source"],
            "width": int(cam.get("width") or DEFAULT_CAMERA_WIDTH),
            "height": int(cam.get("height") or DEFAULT_CAMERA_HEIGHT),
        })
    if not entries:
        entries.append({"id": "Cam_1", "source": "0",
                        "width": DEFAULT_CAMERA_WIDTH, "height": DEFAULT_CAMERA_HEIGHT})
    return entries[0], entries[1:]


_PRIMARY_CAMERA, _EXTRA_CAMERAS = _camera_entries()
_ALL_CAMERA_ENTRIES = [_PRIMARY_CAMERA] + list(_EXTRA_CAMERAS)
CAMERA_ID = _PRIMARY_CAMERA["id"]
CAMERA_INDEX = _PRIMARY_CAMERA["source"]
CAMERA_WIDTH = _PRIMARY_CAMERA["width"]
CAMERA_HEIGHT = _PRIMARY_CAMERA["height"]
SYSTEM_START = time.time()

# Detect the device once so every camera pipeline is told the same device.
device_in_use = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
INFERENCE_DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"Inference device: {device_in_use} | torch {torch.__version__}"
      + (f" | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(0)}"
         if torch.cuda.is_available() else ""))
if not torch.cuda.is_available():
    if "+cu" in torch.__version__:
        print("  torch is a CUDA build but no GPU is visible — check the NVIDIA driver (`nvidia-smi`).")
    else:
        print("  torch is a CPU-only build. For GPU acceleration, reinstall torch from the CUDA index (README step 4).")
print("Note: MediaPipe Pose always runs on CPU regardless of this setting — the "
      "Windows pip build has no GPU delegate. Only the two YOLO calls get the GPU boost.")

# Prefer a custom weapon checkpoint when present; otherwise stock COCO fallback.
WEAPON_MODEL_PATH = find_weapon_model()
if WEAPON_MODEL_PATH:
    print(f"Custom weapon model found: {WEAPON_MODEL_PATH}")
else:
    print("No custom weapon model found — falling back to the stock COCO model.")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Shared integrations / persistence.
c2_client = C2Client()
event_store = EventStore()

app = Flask(__name__)

# ------------------------------------------------------
# Global state shared by all cameras
# ------------------------------------------------------
lock = threading.Lock()
alerts_list = []


def log_alert(alert_type, confidence=0.0, details="", data=None,
              camera_id=None, pipe=None):
    global alerts_list
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cam_id = camera_id or CAMERA_ID
    alert_data = {
        'timestamp': timestamp,
        'type': alert_type,
        'confidence': confidence,
        'details': details,
        'id': len(alerts_list) + 1,
        'camera_id': cam_id,
        'data': data or {}
    }
    alerts_list.insert(0, alert_data)
    if len(alerts_list) > 50:
        alerts_list = alerts_list[:50]

    if pipe is not None:
        pipe.note_alert(alert_type)

    print(f"ALERT [{cam_id}]: {alert_type} at {timestamp} - {details}")

    event_store.append_alert(alert_data)
    try:
        event = build_event(alert_type, confidence, cam_id, details,
                            source_id=c2_client.source_id, data=data)
        event_store.append_event(event)
        c2_client.publish(event)
    except Exception as exc:  # never let integration break the pipeline
        print(f"[C2] publish failed: {exc}")


def _handle_zone_event(ev, pipe):
    """Translate a virtual-fence event into the appropriate alert."""
    if ev['type'] == 'intrusion':
        pipe.alert_throttled(
            ('zone-entry', ev['zone'], ev['track_id']), "Intrusion Detected", 0.9,
            f"{ev['label']} entered restricted zone '{ev['zone']}'", cooldown=5.0,
            data={'zone': ev['zone'], 'track_id': ev['track_id'], 'label': ev['label']})
    elif ev['type'] == 'dwell':
        pipe.alert_throttled(
            ('zone-dwell', ev['zone'], ev['track_id']), "Restricted Zone Dwell", 0.8,
            f"{ev['label']} loitering in '{ev['zone']}' for {ev.get('seconds', 0)}s",
            cooldown=15.0,
            data={'zone': ev['zone'], 'track_id': ev['track_id'],
                  'seconds': ev.get('seconds')})


# ------------------------------------------------------
# Helpers
# ------------------------------------------------------
NOMINAL_FRAME_DT = 1.0 / 30.0


def torso_size(landmarks):
    """Return approximate torso size (used to normalize pose movement)."""
    try:
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]

        shoulder_width = math.hypot(left_shoulder.x - right_shoulder.x,
                                    left_shoulder.y - right_shoulder.y)
        hip_center_y = (left_hip.y + right_hip.y) / 2.0
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2.0
        torso_height = abs(hip_center_y - shoulder_center_y)
        return max(shoulder_width, torso_height, 1e-3)
    except Exception:
        return 1.0


def _iter_person_boxes(yolo_results):
    """Return [(track_id, (x1, y1, x2, y2))] for tracked people in this frame."""
    boxes = getattr(yolo_results, "boxes", None)
    if boxes is None or getattr(boxes, "id", None) is None:
        return []
    people = []
    try:
        for box in boxes:
            try:
                if int(box.cls) != 0 or float(box.conf) <= 0.4:
                    continue
                tid = int(box.id) if box.id is not None else -1
                people.append((tid, tuple(map(int, box.xyxy[0]))))
            except Exception:
                continue
    except Exception:
        return []
    return people


def _object_near_bbox(obj_bbox, person_bbox):
    """True when the object's centre falls inside the person's (slightly
    expanded) box — i.e. the object is held by or right next to that person."""
    x1, y1, x2, y2 = obj_bbox
    px1, py1, px2, py2 = person_bbox
    pw, ph = max(1, px2 - px1), max(1, py2 - py1)
    mx, my = 0.15 * pw, 0.15 * ph
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (px1 - mx) <= cx <= (px2 + mx) and (py1 - my) <= cy <= (py2 + my)


def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _class_name_for(names, cls_id):
    if names is None:
        return ""
    try:
        if isinstance(names, dict):
            return str(names.get(int(cls_id),
                             names.get(str(cls_id), ""))).lower()
        return str(names[int(cls_id)]).lower()
    except Exception:
        return ""


def _cell_phone_boxes(yolo_results, names):
    """COCO 'cell phone' boxes from the person tracker."""
    boxes = getattr(yolo_results, "boxes", None)
    if boxes is None or names is None:
        return []
    found = []
    try:
        for box in boxes:
            try:
                if _class_name_for(names, int(box.cls)) != "cell phone":
                    continue
                if float(box.conf) < 0.25:
                    continue
                found.append(tuple(map(int, box.xyxy[0])))
            except Exception:
                continue
    except Exception:
        return []
    return found


def _overlaps_any_bbox(box, others, min_iou=0.15):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    for other in others:
        if _iou_xyxy(box, other) >= min_iou:
            return True
        ox1, oy1, ox2, oy2 = other
        ow, oh = max(1, ox2 - ox1), max(1, oy2 - oy1)
        if ((ox1 - 0.1 * ow) <= cx <= (ox2 + 0.1 * ow)
                and (oy1 - 0.1 * oh) <= cy <= (oy2 + 0.1 * oh)):
            return True
    return False


def _dedupe_hazardous(detections, iou_threshold=WEAPON_DEDUPE_IOU):
    """Collapse multiple boxes the model puts on one physical weapon."""
    ordered = sorted(detections,
                     key=lambda d: float(d.get("conf", 0.0)), reverse=True)
    kept = []
    for det in ordered:
        if any(_iou_xyxy(det["bbox"], k["bbox"]) >= iou_threshold
               for k in kept):
            continue
        kept.append(det)
    return kept


class PoseAnalyzer:
    """Class to analyze human poses and detect abnormal behaviors."""

    def __init__(self):
        self.normal_standing_threshold = 0.3
        self.fall_threshold = 0.4
        self.movement_threshold = 0.15
        self.running_threshold = 0.5
        self.fall_velocity_threshold = 0.1

    def calculate_pose_metrics(self, landmarks, prev_landmarks=None, dt=None):
        if not landmarks:
            return None

        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
        left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
        right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
        left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]
        right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]

        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2
        hip_center_y = (left_hip.y + right_hip.y) / 2
        knee_center_y = (left_knee.y + right_knee.y) / 2
        ankle_center_y = (left_ankle.y + right_ankle.y) / 2

        body_height = abs(nose.y - ankle_center_y)
        shoulder_width = abs(left_shoulder.x - right_shoulder.x)
        if shoulder_width > 0:
            verticality = min(body_height / shoulder_width, 2.0) / 2.0
        else:
            verticality = 0.5

        head_body_ratio = abs(nose.y - shoulder_center_y) / max(
            abs(shoulder_center_y - ankle_center_y), 0.1)

        movement_intensity = 0.0
        vertical_velocity = 0.0
        if prev_landmarks:
            movement_intensity = self.calculate_movement(landmarks, prev_landmarks)
            prev_hip_y = (prev_landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y +
                          prev_landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y) / 2
            curr_hip_y = (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y +
                          landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y) / 2
            vertical_velocity = curr_hip_y - prev_hip_y

            if dt and dt > 1e-6:
                scale = min(NOMINAL_FRAME_DT / dt, 1.0)
                movement_intensity *= scale
                vertical_velocity *= scale

        return {
            'verticality': verticality,
            'head_body_ratio': head_body_ratio,
            'movement_intensity': movement_intensity,
            'vertical_velocity': vertical_velocity,
            'shoulder_center_y': shoulder_center_y,
            'hip_center_y': hip_center_y,
            'knee_center_y': knee_center_y,
            'ankle_center_y': ankle_center_y
        }

    def calculate_movement(self, current_landmarks, previous_landmarks):
        if not current_landmarks or not previous_landmarks:
            return 0.0

        total_movement = 0.0
        key_points = [
            mp_pose.PoseLandmark.NOSE,
            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER,
            mp_pose.PoseLandmark.LEFT_HIP,
            mp_pose.PoseLandmark.RIGHT_HIP,
            mp_pose.PoseLandmark.LEFT_KNEE,
            mp_pose.PoseLandmark.RIGHT_KNEE
        ]
        for landmark in key_points:
            curr = current_landmarks[landmark.value]
            prev = previous_landmarks[landmark.value]
            distance = math.sqrt((curr.x - prev.x) ** 2 + (curr.y - prev.y) ** 2)
            total_movement += distance
        return total_movement / len(key_points)

    def classify_behavior(self, pose_metrics):
        if not pose_metrics:
            return "unknown", 0.0

        verticality = pose_metrics['verticality']
        movement = pose_metrics['movement_intensity']
        head_body_ratio = pose_metrics['head_body_ratio']
        vertical_velocity = pose_metrics['vertical_velocity']

        if verticality < self.fall_threshold and vertical_velocity > self.fall_velocity_threshold:
            return "fall", 0.95

        if movement > self.running_threshold:
            return "running", 0.8

        abnormal_score = 0.0
        if verticality < self.normal_standing_threshold:
            abnormal_score += 0.3
        if movement > self.movement_threshold:
            abnormal_score += 0.2
        if head_body_ratio < 0.1 or head_body_ratio > 0.6:
            abnormal_score += 0.2

        if abnormal_score > 0.4:
            return "abnormal", abnormal_score
        return "normal", 1.0 - abnormal_score


# ------------------------------------------------------
# Capture reliability + per-stage timing.
# ------------------------------------------------------
CAMERA_RECONNECT_AFTER_FAILURES = int(
    os.environ.get("CAMERA_RECONNECT_AFTER_FAILURES", "20"))
CAMERA_RECONNECT_BACKOFF_START = 1.0
CAMERA_RECONNECT_BACKOFF_MAX = 10.0
CAMERA_OPEN_TIMEOUT_MSEC = int(os.environ.get("CAMERA_OPEN_TIMEOUT_MSEC", "8000"))

_OPEN_TIMEOUT_PROP = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
_READ_TIMEOUT_PROP = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)

STAGE_REPORT_EVERY_N_FRAMES = int(os.environ.get("STAGE_REPORT_EVERY_N_FRAMES", "30"))
STAGE_NAMES = ("night_vision", "person_tracking", "object_detection", "vehicle",
               "anpr", "face", "pose")


def _log_stage_timing(stage_ms, frames, persons, poses, camera_id=""):
    """Log the measured per-frame cost of every pipeline stage."""
    frames = max(1, frames)
    total = stage_ms.get("frame_total", 0.0) / frames
    parts = []
    accounted = 0.0
    for name in STAGE_NAMES:
        ms = stage_ms.get(name, 0.0) / frames
        accounted += ms
        parts.append(f"{name}={ms:.1f}ms")
    other = max(0.0, total - accounted)
    print(f"[Timing{' ' + camera_id if camera_id else ''}] avg/frame over {frames} frames: "
          f"total={total:.0f}ms (throughput ~{1000.0 / max(total, 1e-6):.1f} fps) | "
          f"people={persons} poses={poses} | " + " ".join(parts) +
          f" | other={other:.1f}ms")
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / (1024 * 1024)
        reserved = torch.cuda.memory_reserved() / (1024 * 1024)
        print(f"[GPU] torch.cuda allocated={alloc:.0f}MB reserved={reserved:.0f}MB "
              "(non-zero / growing means this run really is inferring on CUDA)")


class FrameGrabber:
    """Continuously capture from `source`, reconnecting on its own when it drops."""

    def __init__(self, source=0, width=640, height=480):
        if isinstance(source, str) and source.strip().isdigit():
            source = int(source.strip())
        self.source = source
        self.width = width
        self.height = height

        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.frame_size = None
        self.cap = None
        self.consecutive_failures = 0
        self.connected_once = False
        self.status = "connecting"
        self._backoff = CAMERA_RECONNECT_BACKOFF_START

        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _candidate_backends(self):
        if isinstance(self.source, int):
            return [cv2.CAP_DSHOW] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        return [cv2.CAP_ANY, cv2.CAP_FFMPEG]

    def _open_capture(self):
        params = []
        if not isinstance(self.source, int):
            if _OPEN_TIMEOUT_PROP is not None:
                params += [int(_OPEN_TIMEOUT_PROP), int(CAMERA_OPEN_TIMEOUT_MSEC)]
            if _READ_TIMEOUT_PROP is not None:
                params += [int(_READ_TIMEOUT_PROP), int(CAMERA_OPEN_TIMEOUT_MSEC)]

        last_error = f"could not open {self.source!r}"
        for backend in self._candidate_backends():
            cap = None
            try:
                if params:
                    try:
                        cap = cv2.VideoCapture(self.source, backend, params)
                    except TypeError:
                        cap = cv2.VideoCapture(self.source, backend)
                else:
                    cap = cv2.VideoCapture(self.source, backend)
            except Exception as exc:
                last_error = str(exc)
                continue
            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                return cap, ""
            if cap is not None:
                cap.release()
            last_error = (f"backend {backend} could not open {self.source!r} "
                          "(no device / bad URL / unreachable host)")
        return None, last_error

    def _release_cap(self):
        cap, self.cap = self.cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _sleep_backoff(self):
        time.sleep(self._backoff)
        self._backoff = min(self._backoff * 2, CAMERA_RECONNECT_BACKOFF_MAX)

    def _loop(self):
        while self.running:
            if self.cap is None:
                self.status = "reconnecting" if self.connected_once else "connecting"
                cap, error = self._open_capture()
                if cap is None:
                    self.status = f"error: {error}"
                    print(f"[FrameGrabber] {self.source!r}: {error} — retrying in "
                          f"{self._backoff:.0f}s")
                    self._sleep_backoff()
                    continue
                self.cap = cap
                self.connected_once = True
                self.consecutive_failures = 0
                self._backoff = CAMERA_RECONNECT_BACKOFF_START
                self.status = "live"
                print(f"[FrameGrabber] {self.source!r} connected (live)")
                continue

            try:
                success, frame = self.cap.read()
            except Exception as exc:
                if self.consecutive_failures == 0:
                    print(f"[FrameGrabber] {self.source!r}: read raised {exc}")
                success, frame = False, None

            if success and frame is not None:
                self.consecutive_failures = 0
                self._backoff = CAMERA_RECONNECT_BACKOFF_START
                self.status = "live"
                self.frame_size = (frame.shape[1], frame.shape[0])
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
                continue

            self.consecutive_failures += 1
            if self.consecutive_failures >= CAMERA_RECONNECT_AFTER_FAILURES:
                print(f"[FrameGrabber] {self.source!r}: "
                      f"{self.consecutive_failures} failed reads in a row — reconnecting")
                self.status = "reconnecting"
                self.consecutive_failures = 0
                self._release_cap()
                self._sleep_backoff()
            else:
                time.sleep(0.01)

    def resolution(self):
        if self.frame_size:
            return f"{self.frame_size[0]}x{self.frame_size[1]}"
        return f"{self.width}x{self.height} (requested)"

    def get_latest(self):
        with self.lock:
            return self.frame, self.frame_id

    def release(self):
        self.running = False
        self._release_cap()


class StreamCamera:
    """One camera with its own capture, models, detectors and stats.

    Every configured camera runs the full AI pipeline now: person tracking,
    pose/behaviour, weapon detection, vehicles, ANPR, faces, virtual fence and
    night vision are all per-camera. Each pipeline has its own tracker and
    detector instances so two cameras never mix track IDs or state.
    """

    def __init__(self, camera_id, source, width=640, height=480):
        self.id = camera_id
        self.source = str(source)
        self.detect = True
        self.latest_frame = None
        self.latest_frame_seq = 0
        self._lock = threading.Lock()
        self.grabber = FrameGrabber(source, width, height)
        self.running = True
        self._last_frame_id = -1
        self.fps = 0.0
        self.thread = None

        # Per-camera AI models (isolated trackers per camera).
        self.model = YOLO(PERSON_MODEL)
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.pose_analyzer = PoseAnalyzer()
        self.object_detector = ObjectDetector(WEAPON_MODEL_PATH or "yolov8n.pt",
                                              imgsz=320, device=INFERENCE_DEVICE)
        self.vehicle_detector = VehicleDetector()
        self.face_detector = FaceDetector(enabled=ENABLE_FACE_DETECTION,
                                          privacy_blur=FACE_PRIVACY_BLUR)
        self.anpr_reader = ANPRReader(enabled=ENABLE_ANPR, gpu=torch.cuda.is_available())
        self.virtual_fence = VirtualFence(enabled=ENABLE_VIRTUAL_FENCE, camera_id=camera_id)
        self.night_vision = NightVision(enabled=ENABLE_NIGHT_VISION)

        # Per-camera tracking / alert state.
        self.last_alert_time = 0
        self.alert_cooldown = 3
        self.last_plate_by_track = {}
        self.anpr_attempted_tracks = set()
        self.pose_behavior_persisted = {}
        self.active_weapon_alerts = {}
        self.weapon_candidates = {}
        self.confirmed_hazards = []
        self._recent_weapon_positions = deque(maxlen=100)
        self._last_pose_metrics = {}
        self._last_poses_in_frame = 0
        self.pose_history_by_track = defaultdict(lambda: deque(maxlen=RUNNING_DETECTION_FRAMES))
        self.behavior_buffer_by_track = defaultdict(lambda: deque(maxlen=RUNNING_DETECTION_FRAMES))
        self.recent_behaviors_log = deque(maxlen=50)
        self.loitering_tracker = {}
        self._throttle_last = {}

        # Per-camera dashboard stats.
        self.stats = {
            'total_detections': 0,
            'falls_detected': 0,
            'abnormal_behaviors': 0,
            'weapons_detected': 0,
            'system_uptime': SYSTEM_START,
            'fps': 0,
            'pose_detections': 0,
            'vehicles_detected': 0,
            'vehicles_in_frame': 0,
            'vehicles_by_type': {},
            'faces_in_frame': 0,
            'plates_read': 0,
            'intrusions': 0,
            'night_mode': False,
            'brightness': 0.0,
            'motion': False,
            'c2_enabled': False,
            'c2_sent': 0,
            'c2_queued': 0,
        }

    # -------------------------------------------------------------- lifecycle
    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def note_alert(self, alert_type):
        if alert_type == "Fall Detected":
            self.stats['falls_detected'] += 1
        elif alert_type in ("Abnormal Behavior", "Running Detected", "Loitering Detected"):
            self.stats['abnormal_behaviors'] += 1
        elif alert_type == "Weapon Detected":
            self.stats['weapons_detected'] += 1

    def alert_throttled(self, key, alert_type, confidence=0.0, details="",
                        cooldown=5.0, data=None):
        key = (self.id,) + (key if isinstance(key, tuple) else (key,))
        now = time.time()
        if now - self._throttle_last.get(key, 0.0) < cooldown:
            return False
        self._throttle_last[key] = now
        log_alert(alert_type, confidence, details, data=data,
                  camera_id=self.id, pipe=self)
        return True

    def reset_state(self):
        self.last_alert_time = 0
        self.last_plate_by_track.clear()
        self.anpr_attempted_tracks.clear()
        self.pose_behavior_persisted.clear()
        self.active_weapon_alerts.clear()
        self.weapon_candidates.clear()
        self.confirmed_hazards = []
        self._recent_weapon_positions.clear()
        self._last_pose_metrics.clear()
        self._last_poses_in_frame = 0
        self.pose_history_by_track.clear()
        self.behavior_buffer_by_track.clear()
        self.recent_behaviors_log.clear()
        self.loitering_tracker.clear()
        self._throttle_last.clear()
        self.vehicle_detector.reset_stats()
        self.anpr_reader.reset_stats()
        self.virtual_fence.reset_stats()
        self.night_vision.reset_stats()
        self.face_detector.last_faces = []
        self.face_detector.last_count = 0
        for key in ('falls_detected', 'abnormal_behaviors', 'weapons_detected',
                    'vehicles_detected', 'vehicles_in_frame', 'vehicles_by_type',
                    'faces_in_frame', 'plates_read', 'intrusions'):
            if key == 'vehicles_by_type':
                self.stats[key] = {}
            else:
                self.stats[key] = 0

    def stats_snapshot(self):
        payload = dict(self.stats)
        payload['camera_id'] = self.id
        payload['vehicles_by_type'] = dict(self.stats.get('vehicles_by_type', {}))
        return payload

    def detection_snapshot(self):
        return {
            'vehicles': self.vehicle_detector.stats(),
            'faces': self.face_detector.stats(),
            'anpr': self.anpr_reader.stats(),
            'fence': self.virtual_fence.stats(),
            'night': self.night_vision.stats(),
            'object_detector': self.object_detector.stats(),
        }

    def public_stats(self):
        return {
            'camera_id': self.id,
            'source': self.source,
            'detect': True,
            'running': self.latest_frame is not None,
            'status': self.grabber.status,
            'resolution': self.grabber.resolution(),
            'fps': round(self.stats.get('fps', 0), 1),
        }

    # ---------------------------------------------------------------- weapons
    def _update_weapon_candidates(self, hazardous_detections, yolo_results):
        """Confirm hazardous objects over several passes before alerting."""
        now = time.time()
        persons = _iter_person_boxes(yolo_results)
        phone_boxes = _cell_phone_boxes(yolo_results,
                                        getattr(self.model, "names", None))
        confirmed = []
        seen_tids = set()

        for obj in _dedupe_hazardous(hazardous_detections):
            x1, y1, x2, y2 = obj['bbox']
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            label = str(obj['class_name']).lower()
            # The weapon model often calls a mobile phone "handgun". The COCO
            # tracker sees the same box as "cell phone", so drop that hazard.
            if label in GUN_LABELS and _overlaps_any_bbox(obj['bbox'], phone_boxes):
                continue
            ocx, ocy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            best = None
            best_dist = None
            for tid, pbox in persons:
                if not _object_near_bbox(obj['bbox'], pbox):
                    continue
                pcx, pcy = (pbox[0] + pbox[2]) / 2.0, (pbox[1] + pbox[3]) / 2.0
                dist = math.hypot(ocx - pcx, ocy - pcy)
                if best is None or dist < best_dist:
                    best = (tid, pbox)
                    best_dist = dist
            if best is None:
                continue
            tid, pbox = best
            if tid in seen_tids:
                # One physical weapon per person per pass (no double counting).
                continue
            seen_tids.add(tid)
            # Keyed per person, not per class: class flicker on the same weapon
            # must not produce a second count.
            key = tid

            cand = self.weapon_candidates.get(key)
            if cand is None or (now - cand['last_ts']) > WEAPON_CANDIDATE_MAX_GAP:
                cand = {'hits': 0, 'confs': deque(maxlen=5),
                        'labels': deque(maxlen=5), 'last_ts': now}
                self.weapon_candidates[key] = cand
            cand['hits'] += 1
            cand['confs'].append(float(obj['conf']))
            cand['labels'].append(label)
            cand['last_ts'] = now

            mean_conf = sum(cand['confs']) / len(cand['confs'])
            label_use = max(set(cand['labels']),
                            key=lambda v: list(cand['labels']).count(v))
            threshold = self.object_detector.threshold_for(label_use)
            if cand['hits'] >= WEAPON_CONFIRM_HITS and mean_conf >= threshold:
                confirmed.append({
                    'obj': obj,
                    'label': label_use,
                    'conf': float(obj['conf']),
                    'track_id': tid,
                    'person_bbox': pbox,
                    'distance': best_dist,
                })
                duplicate = any(
                    now - seen['ts'] <= WEAPON_ALERT_TIMEOUT
                    and math.hypot(ocx - seen['x'], ocy - seen['y'])
                    <= WEAPON_DUPLICATE_RADIUS
                    for seen in self._recent_weapon_positions
                )
                if key not in self.active_weapon_alerts and not duplicate:
                    log_alert(
                        "Weapon Detected", mean_conf,
                        f"{label_use} confirmed near person "
                        f"({cand['hits']} checks, distance {best_dist:.0f}px)",
                        data={'label': label_use, 'track_id': tid,
                              'confirmed_hits': cand['hits']},
                        camera_id=self.id, pipe=self)
                    self._recent_weapon_positions.append(
                        {'x': ocx, 'y': ocy, 'ts': now})
                self.active_weapon_alerts[key] = now

        self.confirmed_hazards = confirmed

    # ------------------------------------------------------------------- loop
    def _run(self):
        grabber = self.grabber
        print(f"[Camera {self.id}] pipeline started for {self.source!r}")
        frame_count = 0
        start_time = time.time()
        last_processed_frame_id = -1
        last_yolo_results = None
        stage_ms = defaultdict(float)
        stage_frames = 0

        while True:
            frame_perf_start = time.perf_counter()
            current_time = time.time()

            frame, frame_id = grabber.get_latest()
            if frame is None or frame_id == last_processed_frame_id:
                time.sleep(0.005)
                continue
            last_processed_frame_id = frame_id

            frame_count += 1
            frame = cv2.flip(frame, 1)
            # Keep processing and the MJPEG stream light: large camera frames
            # (e.g. 720p phones) are cut to MAX_PROCESS_WIDTH once here.
            if MAX_PROCESS_WIDTH and frame.shape[1] > MAX_PROCESS_WIDTH:
                _scale = MAX_PROCESS_WIDTH / float(frame.shape[1])
                frame = cv2.resize(
                    frame,
                    (MAX_PROCESS_WIDTH,
                     max(1, int(round(frame.shape[0] * _scale)))),
                    interpolation=cv2.INTER_AREA)

            # Night vision / low-light assessment.
            _t = time.perf_counter()
            night_result = self.night_vision.analyze(frame)
            stage_ms['night_vision'] += (time.perf_counter() - _t) * 1000
            frame = night_result['enhanced']
            night_motion = night_result['motion']
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Person detection + tracking (throttled; cached boxes between
            # tracking passes so the feed stays responsive on CPU).
            _t = time.perf_counter()
            track_ran = (last_yolo_results is None
                         or frame_count % PERSON_TRACK_EVERY_N_FRAMES == 0)
            if track_ran:
                last_yolo_results = self.model.track(
                    frame, persist=True, imgsz=PERSON_IMGSZ,
                    tracker=PERSON_TRACKER, device=INFERENCE_DEVICE,
                    verbose=False
                )[0]
            yolo_results = last_yolo_results
            stage_ms['person_tracking'] += (time.perf_counter() - _t) * 1000

            # Hazardous-object pass (throttled) + temporal confirmation.
            detect_pass = (frame_count % OBJECT_DETECT_EVERY_N_FRAMES == 0)
            if detect_pass:
                _t = time.perf_counter()
                all_detections, hazardous_detections = self.object_detector.detect_objects(frame)
                stage_ms['object_detection'] += (time.perf_counter() - _t) * 1000
                self._update_weapon_candidates(hazardous_detections, yolo_results)

            # Cheapest person-presence signal (tracker's own boxes).
            person_in_frame = False
            _boxes = getattr(yolo_results, "boxes", None)
            if _boxes is not None:
                try:
                    for _box in _boxes:
                        if int(_box.cls) == 0 and float(_box.conf) > 0.4:
                            person_in_frame = True
                            break
                except Exception:
                    person_in_frame = False

            annotated_frame = frame.copy()
            self.virtual_fence.draw(annotated_frame)
            person_detected = False
            current_behavior = "idle"
            persons_in_frame = 0
            poses_in_frame = 0
            pose_ran = (frame_count % POSE_EVERY_N_FRAMES == 0)

            # ------------------------------------------------------
            # Vehicles — reuses the tracker's own boxes (no extra inference).
            # ------------------------------------------------------
            vehicle_dets = []
            if ENABLE_VEHICLE_DETECTION:
                _t = time.perf_counter()
                vehicle_dets = self.vehicle_detector.process_boxes(
                    getattr(yolo_results, "boxes", None), frame)
                stage_ms['vehicle'] += (time.perf_counter() - _t) * 1000
                self.vehicle_detector.draw(annotated_frame, vehicle_dets)
                self.stats['vehicles_detected'] = self.vehicle_detector.total_unique
                self.stats['vehicles_in_frame'] = len(vehicle_dets)
                self.stats['vehicles_by_type'] = dict(self.vehicle_detector.by_type)

                fh, fw = frame.shape[:2]
                for v in vehicle_dets:
                    vx1, vy1, vx2, vy2 = v['bbox']
                    vcx, vcy = (vx1 + vx2) // 2, (vy1 + vy2) // 2
                    if ENABLE_VIRTUAL_FENCE:
                        for zone_event in self.virtual_fence.evaluate(
                                v['track_id'],
                                (vcx / fw, vcy / fh),
                                label='vehicle',
                                bbox_norm=(vx1 / fw, vy1 / fh,
                                           vx2 / fw, vy2 / fh)):
                            _handle_zone_event(zone_event, self)
                    if ALERT_ON_NEW_VEHICLE and v['track_id'] >= 0:
                        self.alert_throttled(
                            ('vehicle', v['track_id']), "Vehicle Detected", v['conf'],
                            f"{v['class_name']} ({v['color']}) detected",
                            cooldown=1e9,
                            data={'class': v['class_name'], 'color': v['color']})

            # ------------------------------------------------------
            # ANPR — every new vehicle track is attempted once.
            # ------------------------------------------------------
            _t = time.perf_counter()
            if ENABLE_ANPR and vehicle_dets:
                tried_new = 0
                for v in vehicle_dets:
                    tid = v['track_id']
                    if tid >= 0:
                        if tid in self.anpr_attempted_tracks:
                            continue
                        self.anpr_attempted_tracks.add(tid)
                    elif frame_count % ANPR_EVERY_N_FRAMES != 0:
                        continue
                    if tried_new >= ANPR_MAX_NEW_PER_FRAME:
                        break
                    tried_new += 1
                    record = self.anpr_reader.read_plate(frame, v['bbox'], v['track_id'])
                    if not record:
                        continue
                    self.anpr_reader.draw(annotated_frame, record)
                    if self.last_plate_by_track.get(record['track_id']) != record['plate']:
                        self.last_plate_by_track[record['track_id']] = record['plate']
                        log_alert("ANPR Plate Read", record['confidence'],
                                  f"Plate {record['plate']} on {v['class_name']}",
                                  data={'plate': record['plate'],
                                        'vehicle': v['class_name'],
                                        'track_id': record['track_id']},
                                  camera_id=self.id, pipe=self)
            self.stats['plates_read'] = self.anpr_reader.total_unique
            stage_ms['anpr'] += (time.perf_counter() - _t) * 1000

            # ------------------------------------------------------
            # Faces — Haar cascade on data bundled with OpenCV.
            # ------------------------------------------------------
            _t = time.perf_counter()
            if (ENABLE_FACE_DETECTION and person_in_frame
                    and frame_count % FACE_DETECT_EVERY_N_FRAMES == 0):
                self.face_detector.detect(
                    frame, gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                self.stats['faces_in_frame'] = self.face_detector.last_count
            if ENABLE_FACE_DETECTION and person_in_frame:
                self.face_detector.annotate(annotated_frame, self.face_detector.last_faces)
            elif ENABLE_FACE_DETECTION:
                self.face_detector.last_faces = []
                self.face_detector.last_count = 0
                self.stats['faces_in_frame'] = 0
            stage_ms['face'] += (time.perf_counter() - _t) * 1000

            # Draw confirmed hazardous objects.
            for haz in self.confirmed_hazards:
                obj = haz['obj']
                x1, y1, x2, y2 = obj["bbox"]
                label = haz.get('label') or obj["class_name"]
                conf = obj["conf"]
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(annotated_frame, f"{label} {conf:.2f} (confirmed)",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                pbox = haz.get('person_bbox')
                if pbox:
                    px1, py1, px2, py2 = pbox
                    person_center = ((px1 + px2) // 2, (py1 + py2) // 2)
                    obj_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    cv2.line(annotated_frame, person_center, obj_center, (0, 0, 255), 2)
                    cv2.putText(annotated_frame, "WEAPON ALERT!",
                                (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            # Prune stale track state.
            STALE_TRACK_SECONDS = 10.0
            now_ts = time.time()
            for tid, v in list(self.loitering_tracker.items()):
                if 'positions' in v and len(v['positions']) > 0:
                    last_pos_time = v['positions'][-1][2]
                else:
                    last_pos_time = v.get('start_time', v.get('last_seen', now_ts))
                if now_ts - last_pos_time > STALE_TRACK_SECONDS:
                    self.loitering_tracker.pop(tid, None)
                    self.pose_history_by_track.pop(tid, None)
                    self.pose_behavior_persisted.pop(tid, None)
                    self.behavior_buffer_by_track.pop(tid, None)
                    self._last_pose_metrics.pop(tid, None)

            if ENABLE_VIRTUAL_FENCE:
                self.virtual_fence.prune_stale()

            for wkey, last_seen in list(self.active_weapon_alerts.items()):
                if now_ts - last_seen > WEAPON_ALERT_TIMEOUT:
                    self.active_weapon_alerts.pop(wkey, None)
            for ckey, cand in list(self.weapon_candidates.items()):
                if now_ts - cand['last_ts'] > WEAPON_ALERT_TIMEOUT:
                    self.weapon_candidates.pop(ckey, None)
            for entry in list(self._recent_weapon_positions):
                if now_ts - entry['ts'] > WEAPON_ALERT_TIMEOUT:
                    self._recent_weapon_positions.remove(entry)

            if yolo_results.boxes is not None and getattr(yolo_results.boxes, 'id', None) is not None:
                for box in yolo_results.boxes:
                    cls_id = int(box.cls)
                    conf = float(box.conf)
                    track_id = int(box.id)

                    if cls_id != 0 or conf <= 0.4:
                        continue

                    person_detected = True
                    persons_in_frame += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

                    if ENABLE_VIRTUAL_FENCE:
                        fh, fw = frame.shape[:2]
                        for zone_event in self.virtual_fence.evaluate(
                                track_id,
                                (center_x / fw, center_y / fh),
                                label='person',
                                bbox_norm=(x1 / fw, y1 / fh,
                                           x2 / fw, y2 / fh)):
                            _handle_zone_event(zone_event, self)

                    detections = [(track_id, x1, y1, x2, y2, "person")]
                    annotated_frame = process_person_detections(
                        detections, annotated_frame, camera_id=self.id,
                        record=track_ran)

                    if track_id not in self.loitering_tracker:
                        self.loitering_tracker[track_id] = {
                            'positions': deque(maxlen=150),
                            'start_time': current_time,
                            'ema_movement': 0.0,
                            'running_state': False,
                            'running_negative_counter': 0
                        }
                    self.loitering_tracker[track_id]['positions'].append(
                        (center_x, center_y, current_time))
                    self.loitering_tracker[track_id]['last_seen'] = current_time

                    track_speed = 0.0
                    positions = self.loitering_tracker[track_id]['positions']
                    if len(positions) >= 2:
                        total_dist = 0.0
                        total_dt = 0.0
                        for i in range(1, len(positions)):
                            x0, y0, t0 = positions[i - 1]
                            x1p, y1p, t1p = positions[i]
                            total_dist += math.hypot(x1p - x0, y1p - y0)
                            total_dt += max(1e-3, t1p - t0)
                        if total_dt > 0:
                            track_speed = total_dist / total_dt

                    h, w = rgb_frame.shape[:2]
                    x1c, y1c = max(0, x1), max(0, y1)
                    x2c, y2c = min(w, x2), min(h, y2)
                    person_roi = rgb_frame[y1c:y2c, x1c:x2c]

                    pose_metrics = self._last_pose_metrics.get(track_id)
                    adjusted_landmarks = None
                    confidence = 1.0
                    _t = time.perf_counter()

                    if (pose_ran and person_roi is not None
                            and person_roi.size > 0):
                        roi_h, roi_w = person_roi.shape[:2]
                        max_dim = max(roi_h, roi_w)
                        if max_dim > POSE_ROI_MAX_DIM:
                            scale = POSE_ROI_MAX_DIM / max_dim
                            person_roi_for_pose = cv2.resize(
                                person_roi,
                                (max(1, int(roi_w * scale)), max(1, int(roi_h * scale)))
                            )
                        else:
                            person_roi_for_pose = person_roi
                        pose_results = self.pose.process(person_roi_for_pose)

                        if pose_results and pose_results.pose_landmarks:
                            poses_in_frame += 1

                            adjusted_landmarks = []
                            for landmark in pose_results.pose_landmarks.landmark:
                                adjusted_landmarks.append(
                                    landmark_pb2.NormalizedLandmark(
                                        x=(landmark.x * (x2 - x1) + x1) / frame.shape[1],
                                        y=(landmark.y * (y2 - y1) + y1) / frame.shape[0],
                                        z=landmark.z,
                                        visibility=landmark.visibility
                                    )
                                )

                            # Draw body landmarks only. Face landmarks (0-10)
                            # are not needed and clutter the face with dots.
                            for lm_idx, landmark in enumerate(adjusted_landmarks):
                                if lm_idx <= 10:
                                    continue
                                if landmark.visibility > 0.5:
                                    lx = int(landmark.x * frame.shape[1])
                                    ly = int(landmark.y * frame.shape[0])
                                    cv2.circle(annotated_frame, (lx, ly), 3, (0, 255, 255), -1)

                            track_pose_hist = self.pose_history_by_track[track_id]
                            prev_landmarks, prev_time = (
                                track_pose_hist[-1] if track_pose_hist else (None, None))
                            dt = (current_time - prev_time) if prev_time else None

                            pose_metrics = self.pose_analyzer.calculate_pose_metrics(
                                adjusted_landmarks, prev_landmarks=prev_landmarks, dt=dt
                            )
                            self._last_pose_metrics[track_id] = pose_metrics

                            movement_raw = (pose_metrics.get('movement_intensity', 0.0)
                                            if pose_metrics else 0.0)
                            t_size = torso_size(adjusted_landmarks) if adjusted_landmarks else 1.0
                            normalized_movement = movement_raw / t_size

                            frame_width = frame.shape[1] if frame is not None else 640
                            running_speed_threshold = RUNNING_SPEED_FRACTION * frame_width

                            is_running_by_speed = track_speed > running_speed_threshold
                            is_running_by_movement = normalized_movement > RUNNING_MOVEMENT_THRESHOLD

                            if DEBUG_RUNNING_LOG:
                                print(f"TRACK {track_id}: speed={track_speed:.1f}px/s "
                                      f"thr={running_speed_threshold:.1f} "
                                      f"norm_mv={normalized_movement:.4f} "
                                      f"thr={RUNNING_MOVEMENT_THRESHOLD} "
                                      f"is_speed={is_running_by_speed} "
                                      f"is_mv={is_running_by_movement}")

                            if is_running_by_speed and is_running_by_movement:
                                label, confidence = 'running', 0.9
                            else:
                                label, confidence = self.pose_analyzer.classify_behavior(pose_metrics)

                            track_behavior_buf = self.behavior_buffer_by_track[track_id]
                            track_behavior_buf.append(label)
                            track_pose_hist.append((adjusted_landmarks, current_time))
                            self.recent_behaviors_log.append(
                                {'track_id': track_id, 'behavior': label,
                                 'time': current_time, 'camera_id': self.id})

                    stage_ms['pose'] += (time.perf_counter() - _t) * 1000

                    stable_behavior = 'normal'
                    track_behavior_buf = self.behavior_buffer_by_track[track_id]
                    if len(track_behavior_buf) == track_behavior_buf.maxlen:
                        fall_count = track_behavior_buf.count('fall')
                        running_count = track_behavior_buf.count('running')
                        abnormal_count = track_behavior_buf.count('abnormal')

                        if fall_count >= max(7, int(0.6 * track_behavior_buf.maxlen)):
                            stable_behavior = 'fall'
                        elif running_count >= RUNNING_CONFIRM_COUNT:
                            stable_behavior = 'running'
                        elif abnormal_count >= max(6, int(0.5 * track_behavior_buf.maxlen)):
                            stable_behavior = 'abnormal'

                    if poses_in_frame and self.pose_behavior_persisted.get(track_id) != stable_behavior:
                        self.pose_behavior_persisted[track_id] = stable_behavior
                        try:
                            event_store.append_pose_sequence(track_id, {
                                'behavior': stable_behavior,
                                'confidence': round(confidence, 3),
                                'samples': len(self.pose_history_by_track[track_id]),
                                'camera_id': self.id,
                            })
                        except Exception:
                            pass

                    lt = self.loitering_tracker[track_id]
                    if stable_behavior == 'running':
                        lt['running_state'] = True
                        lt['running_negative_counter'] = 0
                        current_behavior = 'running'
                    elif lt.get('running_state', False):
                        lt['running_negative_counter'] += 1
                        if lt['running_negative_counter'] >= RUNNING_HYSTERESIS_COUNT:
                            lt['running_state'] = False
                            lt['running_negative_counter'] = 0
                            current_behavior = stable_behavior
                        else:
                            current_behavior = 'running'
                    else:
                        current_behavior = stable_behavior

                    current_time = time.time()
                    if (current_behavior == 'fall'
                            and current_time - self.last_alert_time > self.alert_cooldown):
                        log_alert("Fall Detected", 0.95, "Consistent fall detected",
                                  camera_id=self.id, pipe=self)
                        self.last_alert_time = current_time
                    elif (current_behavior == 'running'
                          and current_time - self.last_alert_time > self.alert_cooldown):
                        log_alert("Running Detected", 0.85, "Consistent running detected",
                                  camera_id=self.id, pipe=self)
                        self.last_alert_time = current_time
                    elif (current_behavior == 'abnormal'
                          and current_time - self.last_alert_time > self.alert_cooldown):
                        log_alert("Abnormal Behavior", 0.75, "Consistent abnormal behavior",
                                  camera_id=self.id, pipe=self)
                        self.last_alert_time = current_time

                    if current_behavior == "fall":
                        color, text = (0, 0, 255), f"FALL DETECTED! ({confidence:.2f})"
                    elif current_behavior == "running":
                        color, text = (0, 100, 255), f"Running Detected ({confidence:.2f})"
                    elif current_behavior == "abnormal":
                        color, text = (0, 165, 255), f"Abnormal Behavior ({confidence:.2f})"
                    else:
                        color, text = (0, 255, 0), f"Normal Activity ({confidence:.2f})"

                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated_frame, f"ID: {track_id} | {text}",
                                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                    if pose_metrics:
                        metrics_text = (f"V:{pose_metrics['verticality']:.2f} "
                                        f"M:{pose_metrics['movement_intensity']:.2f}")
                        cv2.putText(annotated_frame, metrics_text,
                                    (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                    (255, 255, 255), 1)

                    if current_behavior == "fall":
                        overlay = annotated_frame.copy()
                        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 60), (0, 0, 255), -1)
                        cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)
                        cv2.putText(annotated_frame, "EMERGENCY: FALL DETECTED",
                                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                    (255, 255, 255), 2)

            if pose_ran:
                self._last_poses_in_frame = poses_in_frame
            else:
                poses_in_frame = self._last_poses_in_frame

            self.night_vision.annotate(annotated_frame)

            # System info overlay.
            info_y = frame.shape[0] - 80
            cv2.rectangle(annotated_frame, (0, info_y), (frame.shape[1], frame.shape[0]),
                          (0, 0, 0), -1)
            status = "ANALYZING" if person_detected else "MONITORING"
            cv2.putText(annotated_frame, f"Camera: {self.id} | Status: {status}",
                        (10, info_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Behavior: {current_behavior.upper()}",
                        (10, info_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)

            self.stats['total_detections'] = persons_in_frame
            self.stats['pose_detections'] = poses_in_frame
            self.stats['intrusions'] = self.virtual_fence.intrusions
            self.stats['night_mode'] = self.night_vision.night_mode
            self.stats['brightness'] = round(self.night_vision.brightness, 1)
            self.stats['motion'] = night_motion
            self.stats['c2_enabled'] = c2_client.enabled
            self.stats['c2_sent'] = c2_client.sent
            self.stats['c2_queued'] = c2_client.queue.qsize()

            if ENABLE_NIGHT_VISION and self.night_vision.night_mode and night_motion:
                self.alert_throttled('night-motion', "Night-time Movement", 0.6,
                                     "Movement detected in low-light conditions",
                                     cooldown=10.0)

            if frame_count % 10 == 0:
                self.fps = 10.0 / max(1e-6, time.time() - start_time)
                self.stats['fps'] = self.fps
                start_time = time.time()
            cv2.putText(annotated_frame, f"FPS: {self.stats['fps']:.1f}",
                        (10, info_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)

            uptime = int(time.time() - self.stats['system_uptime'])
            cv2.putText(annotated_frame, f"Uptime: {uptime // 60}:{uptime % 60:02d}",
                        (frame.shape[1] - 130, info_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Poses: {self.stats['pose_detections']}",
                        (frame.shape[1] - 130, info_y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Weapons: {self.stats['weapons_detected']}",
                        (frame.shape[1] - 130, info_y + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            with self._lock:
                ret, jpeg = cv2.imencode('.jpg', annotated_frame,
                                         [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ret:
                    self.latest_frame = jpeg.tobytes()
                    self.latest_frame_seq += 1

            stage_ms['frame_total'] += (time.perf_counter() - frame_perf_start) * 1000
            stage_frames += 1
            if stage_frames >= STAGE_REPORT_EVERY_N_FRAMES:
                _log_stage_timing(stage_ms, stage_frames, persons_in_frame,
                                  poses_in_frame, camera_id=self.id)
                stage_ms.clear()
                stage_frames = 0


# Build every camera pipeline now that StreamCamera is defined.
_STREAM_CAMERAS = [
    StreamCamera(cam["id"], cam["source"], cam["width"], cam["height"])
    for cam in _ALL_CAMERA_ENTRIES
]
_PRIMARY_PIPELINE = _STREAM_CAMERAS[0]
_CAMERA_BY_ID = {cam.id: cam for cam in _STREAM_CAMERAS}

# Module-level aliases for the primary camera (used by the default API paths and
# kept for backwards compatibility).
vehicle_detector = _PRIMARY_PIPELINE.vehicle_detector
face_detector = _PRIMARY_PIPELINE.face_detector
anpr_reader = _PRIMARY_PIPELINE.anpr_reader
virtual_fence = _PRIMARY_PIPELINE.virtual_fence
night_vision = _PRIMARY_PIPELINE.night_vision
object_detector = _PRIMARY_PIPELINE.object_detector

print(f"AI models loaded for {len(_STREAM_CAMERAS)} camera(s): "
      f"{', '.join(c.id for c in _STREAM_CAMERAS)}")
_od_stats = object_detector.stats()
if _od_stats["custom_weapon_model"]:
    print(f"Custom weapon model classes: {_od_stats['model_classes']}")
    print(f"Flagging as hazardous: {_od_stats['hazardous_classes']} "
          "(override with HAZARDOUS_LABELS=knife,gun)")
print(f"ANPR backend: {anpr_reader.backend} | Faces: "
      f"{'on' if face_detector.available else 'unavailable'} | "
      f"Zones: {len(virtual_fence.list_zones())} | "
      f"C2: {'on' if c2_client.enabled else 'off'}")
if ENABLE_VIRTUAL_FENCE and not virtual_fence.list_zones():
    print("[VirtualFence] No zones loaded — draw one on the dashboard video "
          "(Draw Zone button) or POST /api/zones.")


def _pipeline_for(camera_id=None):
    if camera_id and camera_id in _CAMERA_BY_ID:
        return _CAMERA_BY_ID[camera_id]
    return _PRIMARY_PIPELINE


def _camera_listing():
    """Uniform list of every configured camera for the dashboard/API."""
    return [cam.public_stats() for cam in _STREAM_CAMERAS]


def _reload_all_zones():
    for cam in _STREAM_CAMERAS:
        cam.virtual_fence.load()


def generate_frames_from(cam):
    last_seq = -1
    while True:
        with cam._lock:
            frame = cam.latest_frame
            seq = cam.latest_frame_seq
        if frame is not None and seq != last_seq:
            last_seq = seq
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            # Poll quickly so a new frame goes out without extra stream delay.
            time.sleep(0.005)


def generate_frames():
    return generate_frames_from(_PRIMARY_PIPELINE)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames_from(_PRIMARY_PIPELINE),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed/<camera_id>')
def video_feed_camera(camera_id):
    cam = _CAMERA_BY_ID.get(camera_id)
    if cam is None:
        return jsonify({'status': 'error', 'message': f'unknown camera {camera_id}'}), 404
    return Response(generate_frames_from(cam),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/cameras')
def get_cameras():
    return jsonify({'cameras': _camera_listing()})


@app.route('/api/alerts')
def get_alerts():
    return jsonify({'alerts': alerts_list[:10], 'total_alerts': len(alerts_list)})


@app.route('/api/stats')
def get_stats():
    pipe = _pipeline_for(request.args.get('camera'))
    payload = pipe.stats_snapshot()
    payload['cameras'] = _camera_listing()
    return jsonify(payload)


@app.route('/api/test_alert')
def test_alert():
    log_alert("Test Alert", 0.95, "Manual test triggered",
              camera_id=CAMERA_ID, pipe=_PRIMARY_PIPELINE)
    return jsonify({'status': 'success', 'message': 'Test alert generated'})


@app.route('/api/behavior_history')
def get_behavior_history():
    pipe = _pipeline_for(request.args.get('camera'))
    total_pose_history = sum(len(h) for h in pipe.pose_history_by_track.values())
    return jsonify({
        'camera_id': pipe.id,
        'pose_history_length': total_pose_history,
        'active_tracks': len(pipe.pose_history_by_track),
        'recent_behaviors': list(pipe.recent_behaviors_log)[-5:]
    })


@app.route('/api/weapon_detections')
def get_weapon_detections():
    weapon_alerts = [alert for alert in alerts_list if alert['type'] == 'Weapon Detected']
    return jsonify({'weapon_alerts': weapon_alerts[:10],
                    'total_weapon_alerts': len(weapon_alerts)})


@app.route('/api/clear_alerts', methods=['POST'])
def clear_alerts():
    global alerts_list
    alerts_list = []
    for cam in _STREAM_CAMERAS:
        cam.reset_state()
    return jsonify({'status': 'success', 'message': 'Alerts cleared successfully'})


@app.route('/api/detections')
def get_detections():
    """Combined snapshot of every detector: vehicles, faces, plates, zones, night."""
    pipe = _pipeline_for(request.args.get('camera'))
    if pipe is _PRIMARY_PIPELINE:
        payload = {
            'vehicles': vehicle_detector.stats(),
            'faces': face_detector.stats(),
            'anpr': anpr_reader.stats(),
            'fence': virtual_fence.stats(),
            'night': night_vision.stats(),
            'object_detector': object_detector.stats(),
        }
    else:
        payload = pipe.detection_snapshot()
    payload['camera_id'] = pipe.id
    return jsonify(payload)


@app.route('/api/vehicles')
def get_vehicles():
    pipe = _pipeline_for(request.args.get('camera'))
    if pipe is _PRIMARY_PIPELINE:
        return jsonify(vehicle_detector.stats())
    return jsonify(pipe.vehicle_detector.stats())


@app.route('/api/anpr')
def get_anpr():
    pipe = _pipeline_for(request.args.get('camera'))
    if pipe is _PRIMARY_PIPELINE:
        return jsonify(anpr_reader.stats())
    return jsonify(pipe.anpr_reader.stats())


@app.route('/api/faces')
def get_faces():
    pipe = _pipeline_for(request.args.get('camera'))
    if pipe is _PRIMARY_PIPELINE:
        return jsonify(face_detector.stats())
    return jsonify(pipe.face_detector.stats())


@app.route('/api/zones', methods=['GET', 'POST'])
def zones():
    """List zones, or add one drawn on the dashboard.

    POST body: {"name", "points" (>=3 normalised [x,y]), "camera_id",
                "dwell_seconds"}.
    """
    camera_id = request.args.get('camera')
    if request.method == 'POST':
        payload = request.get_json(silent=True) or {}
        name = (payload.get('name') or '').strip()
        points = payload.get('points')
        camera_id = payload.get('camera_id') or camera_id or CAMERA_ID
        if not name or not points or len(points) < 3:
            return jsonify({'status': 'error',
                            'message': 'name and points (>=3 [x,y] pairs) are required'}), 400
        if camera_id not in _CAMERA_BY_ID:
            return jsonify({'status': 'error',
                            'message': f'unknown camera {camera_id}'}), 400
        try:
            clean_points = []
            for p in points:
                px, py = float(p[0]), float(p[1])
                if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                    raise ValueError('points must be normalised (0-1)')
                clean_points.append([px, py])
            fence = _CAMERA_BY_ID[camera_id].virtual_fence
            fence.add_zone(name, clean_points, payload.get('dwell_seconds'),
                           camera_id=camera_id)
            _reload_all_zones()
        except Exception as exc:
            return jsonify({'status': 'error', 'message': str(exc)}), 400
        return jsonify({'status': 'success', 'camera_id': camera_id,
                        'zones': fence.list_zones()})
    pipe = _pipeline_for(camera_id)
    return jsonify(pipe.virtual_fence.stats())


@app.route('/api/zones/<name>', methods=['DELETE'])
def delete_zone(name):
    camera_id = request.args.get('camera') or CAMERA_ID
    if camera_id not in _CAMERA_BY_ID:
        return jsonify({'status': 'error', 'message': f'unknown camera {camera_id}'}), 400
    fence = _CAMERA_BY_ID[camera_id].virtual_fence
    removed = fence.remove_zone(name, camera_id=camera_id)
    if removed:
        _reload_all_zones()
    return jsonify({'status': 'success' if removed else 'not_found'})


@app.route('/api/c2/status')
def c2_status():
    return jsonify(c2_client.status())


@app.route('/api/c2/test', methods=['POST'])
def c2_test():
    ok = c2_client.send_test()
    return jsonify({'status': 'success' if ok else 'disabled', 'c2': c2_client.status()})


@app.route('/api/report')
def generate_report():
    """Build a full snapshot report and persist it under data/reports/."""
    primary_stats = _PRIMARY_PIPELINE.stats_snapshot()
    primary_stats['cameras'] = _camera_listing()
    report = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'system': 'Enhanced Smart Surveillance System v2.0',
        'camera_id': CAMERA_ID,
        'stats': primary_stats,
        'alerts_recent': alerts_list[:50],
        'detections': {
            'vehicles': vehicle_detector.stats(),
            'faces': face_detector.stats(),
            'anpr': anpr_reader.stats(),
            'fence': virtual_fence.stats(),
            'night': night_vision.stats(),
            'object_detector': object_detector.stats(),
        },
        'per_camera': [
            {'camera_id': cam.id,
             'stats': cam.stats_snapshot(),
             'detections': cam.detection_snapshot()}
            for cam in _STREAM_CAMERAS
        ],
        'storage': event_store.stats(),
    }
    report['saved_to'] = event_store.save_report(report)
    return jsonify(report)


if __name__ == '__main__':
    print("Starting Enhanced Smart Surveillance System...")
    print(f"Camera source: {CAMERA_INDEX} @ {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
    print(f"Cameras: {', '.join(f'{c.id}={c.source}' for c in _STREAM_CAMERAS)}")
    os.makedirs('templates', exist_ok=True)

    for _cam in _STREAM_CAMERAS:
        _cam.start()

    print("Open your browser and go to: http://localhost:5000")
    app.run(host='0.0.0.0', debug=False, port=5000, use_reloader=False)
