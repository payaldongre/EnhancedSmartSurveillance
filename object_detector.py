import os

from ultralytics import YOLO

# Hazardous objects that ACTUALLY exist in the COCO-80 class set that a stock
# yolov8n/s.pt is trained on. Anything not in COCO (handgun, rifle, shotgun,
# axe, ...) can never be detected by the stock model no matter the threshold.
# NOTE: "bottle" and "scissors" were removed from the stock hazard list: with
# COCO weights they are the main source of false weapon alerts (a pen or a
# folded sheet of paper is routinely classified as scissors/knife, and every
# water bottle next to a person alerted). A real weapon is expected to come
# from a custom weapon model; the stock model is only a coarse fallback.
COCO_HAZARDOUS = ["knife", "baseball bat"]

# Keywords used to auto-detect weapon classes when a CUSTOM model is loaded.
WEAPON_KEYWORDS = [
    "knife", "gun", "handgun", "pistol", "rifle", "shotgun", "firearm",
    "weapon", "axe", "machete", "sword", "scissors", "bat", "blade", "grenade",
]

# Where a trained weapon model is looked for, in priority order.
CUSTOM_MODEL_CANDIDATES = [
    "models/weapons/best.pt",
    "models/best.pt",
    "best.pt",
    "runs/detect/train/weights/best.pt",
]

# Some classes are over-predicted by public weapon models (a mobile phone is
# often labelled "handgun"). They need a higher confidence than the base
# HAZARDOUS_CONF_THRESHOLD. Override per class with HAZARDOUS_CONF_HANDGUN etc.
DEFAULT_CLASS_CONF_OVERRIDES = {
    "handgun": 0.68,
    "rifle": 0.68,
}


def find_weapon_model():
    """Return the path of a custom weapon model if one is present, else None."""
    env_path = os.environ.get("WEAPON_MODEL_PATH", "").strip()
    if env_path:
        return env_path if os.path.exists(env_path) else None
    for candidate in CUSTOM_MODEL_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    return None


def _is_stock_model(model_path):
    name = os.path.basename(str(model_path)).lower()
    return name.startswith("yolov8") and name.endswith(".pt") and "cust" not in name


class ObjectDetector:
    """Detect hazardous objects using YOLOv8.

    FIX NOTES (see PATCH_NOTES.md for full explanation):
    - The previous hazardous_labels list included "handgun", "rifle", "shotgun",
      "axe", "hammer", "screwdriver" — none of these exist in the COCO-80 class
      set that a stock yolov8n.pt is trained on, so they could NEVER be detected
      no matter the confidence threshold. They are removed here (dead weight).
    - "bat" never matched COCO's actual class name, which is "baseball bat".
      Fixed to the correct string.
    - "bottle" and "scissors" were removed from COCO_HAZARDOUS because they
      caused the pen / folded-paper false weapon alerts; app.py also requires
      repeated detections next to a person before raising a weapon alert.
    - Added `imgsz` param (default 320) — the old code ran this model at full
      frame resolution with no imgsz cap, which was actually the single most
      expensive call in the whole per-frame pipeline. Capping it here is one
      of the biggest lag fixes.

    CUSTOM WEAPON MODEL SUPPORT:
    - Pass `model_path` pointing at a weapon-trained checkpoint (e.g. the
      Roboflow knife+gun `best.pt`). When a non-stock model is detected, every
      class the model was trained on is treated as hazardous automatically
      (that model exists only to find weapons), so adding a class to the
      training set needs no code change here.
    - Use `find_weapon_model()` to locate the weights; falls back to the stock
      COCO model (knife / scissors / baseball bat / bottle only) when absent.
    """

    def __init__(self, model_path="yolov8n.pt", conf=0.4, imgsz=320, device="cpu",
                 hazardous_labels=None):
        self.model = YOLO(model_path)
        self.model_path = str(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device  # FIX: explicit device instead of relying on auto-detect
        self.is_custom = not _is_stock_model(model_path)
        self.class_names = list(self.model.names.values()) if hasattr(self.model, "names") else []

        env_labels = os.environ.get("HAZARDOUS_LABELS", "").strip()
        if hazardous_labels is not None:
            self.hazardous_labels = [l.lower() for l in hazardous_labels]
        elif env_labels:
            # Explicit override, e.g. HAZARDOUS_LABELS=knife,handgun. Use this to
            # pin the exact hazardous classes when a custom model has extra
            # non-weapon classes (some public datasets bundle "person" for context).
            self.hazardous_labels = [l.strip().lower() for l in env_labels.split(",") if l.strip()]
        elif self.is_custom:
            # A weapon-specific checkpoint: normally every class is a hazard, but a
            # dataset often bundles a class that is not itself a weapon. Keep only
            # classes whose names look weapon-like so those can never be mis-flagged,
            # and fall back to treating every class as a hazard if none match (the
            # model exists only to find weapons).
            matched = [n.lower() for n in self.class_names
                       if any(k in n.lower() for k in WEAPON_KEYWORDS)]
            self.hazardous_labels = matched or [n.lower() for n in self.class_names]
        else:
            self.hazardous_labels = list(COCO_HAZARDOUS)

        # Separate, tunable threshold for flagging as hazardous vs. just detecting.
        # If a weapon/object disappears when partially occluded (hand/body covering
        # part of it), try lowering this — tradeoff is more false positives.
        # Default raised from 0.4 to 0.55 to cut pen / folded-paper false
        # positives (COCO confuses thin objects with knife/scissors at low conf).
        self.hazardous_conf_threshold = float(
            os.environ.get("HAZARDOUS_CONF_THRESHOLD", "0.55"))

        # Per-class confidence floors (e.g. handgun needs 0.68, not 0.55).
        self.class_conf_thresholds = {}
        for cls_name in self.hazardous_labels:
            override = DEFAULT_CLASS_CONF_OVERRIDES.get(cls_name, 0.0)
            env_key = "HAZARDOUS_CONF_" + str(cls_name).upper()
            if env_key in os.environ:
                try:
                    override = float(os.environ[env_key])
                except ValueError:
                    pass
            if override > 0:
                self.class_conf_thresholds[cls_name] = max(
                    self.hazardous_conf_threshold, override)

    def threshold_for(self, class_name):
        """Confidence a class must pass to be flagged (per-class overrides)."""
        return self.class_conf_thresholds.get(
            str(class_name).lower(), self.hazardous_conf_threshold)

    def _is_hazardous(self, class_name, conf):
        return (class_name.lower() in self.hazardous_labels
                and conf > self.threshold_for(class_name))

    def detect_objects(self, frame):
        """Run YOLO detection and return all results and hazardous objects."""
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz,
                             device=self.device, verbose=False)
        detections = []
        hazardous_detections = []

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, cf, cls in zip(boxes, confs, classes):
                x1, y1, x2, y2 = map(int, box)
                class_name = self.model.names[int(cls)]

                detection = {
                    "bbox": (x1, y1, x2, y2),
                    "conf": float(cf),
                    "class": int(cls),
                    "class_name": class_name
                }
                detections.append(detection)

                if self._is_hazardous(class_name, float(cf)):
                    hazardous_detections.append(detection)

        return detections, hazardous_detections

    def stats(self):
        return {
            "model": os.path.basename(self.model_path),
            "custom_weapon_model": self.is_custom,
            "hazardous_classes": self.hazardous_labels,
            "model_classes": self.class_names,
        }
