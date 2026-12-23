"""Virtual fence / restricted-zone intrusion detection.

Completes the "Virtual fence intrusion detection" objective.

Zones are polygons stored in a JSON config file (default `zones.json`) using
resolution-independent NORMALISED coordinates (0.0-1.0 of frame width/height),
so the same file works no matter what camera resolution you run at.

Zones are drawn by the user on the dashboard video (POST /api/zones with
`camera_id`) instead of being hardcoded. Each zone belongs to the camera it was
drawn on, so a fence mapped on one camera does not leak onto the others. A zone
without a `camera_id` is treated as a shared/legacy zone that applies to every
camera.

Per tracked object the manager emits three event kinds:
    intrusion — object entered a restricted zone
    dwell     — object has stayed inside past the zone's dwell time (loitering)
    exit      — object left the zone

State is kept per (track_id, zone) so repeated frames inside the zone do not
re-fire the alert — same de-duplication philosophy as the weapon alerts.
"""

import json
import os
import time

import cv2
import numpy as np

DEFAULT_CONFIG = "zones.json"

# Distinct outline colours cycled per zone.
_ZONE_COLORS = [(0, 0, 255), (0, 200, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0)]


def _point_in_polygon(pt, polygon) -> bool:
    if not polygon or len(polygon) < 3:
        return False
    contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0


def _bbox_touches_polygon(bbox_norm, polygon) -> bool:
    """True when any part of the object's box overlaps the zone.

    A walking person's box centre is at chest height, so a zone drawn on the
    floor is entered by the feet first. We test the centre, bottom (feet) and
    side points, plus the zone corners inside the box.
    """
    if not polygon or len(polygon) < 3:
        return False
    x1, y1, x2, y2 = [float(v) for v in bbox_norm]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    samples = ((cx, cy), (cx, y2), (cx, y1),
               (x1, y2), (x2, y2), (x1, cy), (x2, cy))
    for pt in samples:
        if _point_in_polygon(pt, polygon):
            return True
    for vx, vy in polygon:
        if x1 <= vx <= x2 and y1 <= vy <= y2:
            return True
    return False


class VirtualFence:
    def __init__(self, config_path=None, enabled=True, default_dwell_seconds=5.0,
                 camera_id=None):
        self.config_path = config_path or os.environ.get("ZONES_CONFIG", DEFAULT_CONFIG)
        self.enabled = enabled
        self.default_dwell_seconds = default_dwell_seconds
        self.camera_id = camera_id

        self.zones = []
        self.load()

        # track_id -> { zone_name: {"inside": bool, "enter_time": float, "dwell_fired": bool} }
        self.track_state = {}
        self.track_last_seen = {}
        self.intrusions = 0
        self.dwell_events = 0

    # ---------------------------------------------------------------- config
    def load(self):
        if not os.path.exists(self.config_path):
            self.zones = []
            return
        try:
            with open(self.config_path, "r") as f:
                data = json.load(f)
            zones = data.get("zones", data if isinstance(data, list) else [])
            self.zones = [z for z in zones if self._valid_zone(z)]
        except Exception as exc:
            print(f"[VirtualFence] Could not read {self.config_path}: {exc}")
            self.zones = []

    def save(self):
        try:
            payload = {
                "note": "Normalised coordinates (0-1) relative to frame width/height. "
                        "Zones are drawn on the dashboard and tagged with camera_id.",
                "zones": self.zones,
            }
            with open(self.config_path, "w") as f:
                json.dump(payload, f, indent=2)
            return True
        except Exception as exc:
            print(f"[VirtualFence] Could not write {self.config_path}: {exc}")
            return False

    @staticmethod
    def _valid_zone(zone) -> bool:
        return (isinstance(zone, dict) and zone.get("name")
                and isinstance(zone.get("points"), list) and len(zone["points"]) >= 3)

    def _zone_matches_camera(self, zone, camera_id=None):
        """A zone belongs to its camera; a zone without camera_id is shared."""
        target = self.camera_id if camera_id is None else camera_id
        if target is None:
            return True
        zone_cam = zone.get("camera_id")
        return zone_cam is None or zone_cam == "" or zone_cam == target

    def _visible_zones(self, camera_id=None):
        if self.camera_id is None and camera_id is None:
            return list(self.zones)
        return [z for z in self.zones if self._zone_matches_camera(z, camera_id)]

    # ----------------------------------------------------------------- mutate
    def add_zone(self, name, points, dwell_seconds=None, kind="restricted",
                 persist=True, camera_id=None):
        cam_id = camera_id if camera_id is not None else self.camera_id
        zone = {
            "name": name,
            "points": [[float(p[0]), float(p[1])] for p in points],
            "kind": kind,
            "dwell_seconds": float(dwell_seconds) if dwell_seconds else self.default_dwell_seconds,
        }
        if cam_id:
            zone["camera_id"] = str(cam_id)
        # Replace only an existing zone with the same name on the same camera.
        self.zones = [
            z for z in self.zones
            if not (z["name"] == name and z.get("camera_id") == zone.get("camera_id"))
        ] + [zone]
        if persist:
            self.save()
        return zone

    def remove_zone(self, name, camera_id=None):
        cam_id = camera_id if camera_id is not None else self.camera_id
        before = len(self.zones)

        def keep(z):
            if z["name"] != name:
                return True
            if cam_id is not None and z.get("camera_id") not in (None, "", cam_id):
                return True
            return False

        self.zones = [z for z in self.zones if keep(z)]
        removed = before != len(self.zones)
        if removed:
            self.save()
        return removed

    def list_zones(self, camera_id=None):
        return self._visible_zones(camera_id)

    # --------------------------------------------------------------- runtime
    def evaluate(self, track_id, point_norm, label="person", bbox_norm=None):
        """Check one object position against every zone. Returns a list of events.

        `point_norm` is the object centre; `bbox_norm` (x1, y1, x2, y2 in 0-1)
        lets a zone trigger when the object's feet or box enter it even if the
        box centre is still outside.
        """
        if not self.enabled:
            return []
        zones = self._visible_zones()
        if not zones:
            return []

        events = []
        state = self.track_state.setdefault(track_id, {})
        now = time.time()
        self.track_last_seen[track_id] = now

        for zone in zones:
            name = zone["name"]
            inside = _point_in_polygon(point_norm, zone["points"])
            if not inside and bbox_norm is not None:
                inside = _bbox_touches_polygon(bbox_norm, zone["points"])
            zstate = state.setdefault(
                name, {"inside": False, "enter_time": 0.0, "dwell_fired": False})

            if inside and not zstate["inside"]:
                zstate.update(inside=True, enter_time=now, dwell_fired=False)
                self.intrusions += 1
                events.append({
                    "type": "intrusion", "zone": name, "track_id": track_id,
                    "label": label, "kind": zone.get("kind", "restricted"),
                })
            elif inside and zstate["inside"]:
                dwell = zone.get("dwell_seconds", self.default_dwell_seconds)
                if not zstate["dwell_fired"] and (now - zstate["enter_time"]) >= dwell:
                    zstate["dwell_fired"] = True
                    self.dwell_events += 1
                    events.append({
                        "type": "dwell", "zone": name, "track_id": track_id,
                        "label": label, "kind": zone.get("kind", "restricted"),
                        "seconds": round(now - zstate["enter_time"], 1),
                    })
            elif not inside and zstate["inside"]:
                zstate.update(inside=False, enter_time=0.0, dwell_fired=False)
                events.append({
                    "type": "exit", "zone": name, "track_id": track_id,
                    "label": label, "kind": zone.get("kind", "restricted"),
                })

        return events

    def drop_tracks(self, active_ids):
        """Forget state for tracks that are no longer being tracked."""
        for tid in list(self.track_state.keys()):
            if tid not in active_ids:
                self.track_state.pop(tid, None)
                self.track_last_seen.pop(tid, None)

    def prune_stale(self, max_age=5.0):
        """Drop fence state for tracks not seen for `max_age` seconds."""
        now = time.time()
        for tid in list(self.track_state.keys()):
            if now - self.track_last_seen.get(tid, 0.0) > max_age:
                self.track_state.pop(tid, None)
                self.track_last_seen.pop(tid, None)

    def active_zone_names(self):
        """Names of zones that currently have at least one object inside."""
        names = set()
        for state in self.track_state.values():
            for name, zstate in state.items():
                if zstate.get("inside"):
                    names.add(name)
        return names

    # ------------------------------------------------------------------ draw
    def draw(self, frame):
        if not self.enabled or frame is None:
            return frame
        zones = self._visible_zones()
        if not zones:
            return frame
        h, w = frame.shape[:2]
        overlay = frame.copy()
        active = self.active_zone_names()
        for i, zone in enumerate(zones):
            pts = np.array(
                [[int(p[0] * w), int(p[1] * h)] for p in zone["points"]], dtype=np.int32)
            intruded = zone["name"] in active
            color = (0, 0, 255) if intruded else _ZONE_COLORS[i % len(_ZONE_COLORS)]
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(frame, [pts], True, color, 4 if intruded else 2)
            x, y = pts[0]
            label = (f"INTRUSION: {zone['name']}" if intruded
                     else f"ZONE: {zone['name']}")
            cv2.putText(frame, label, (x + 5, max(18, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
        return frame

    def reset_stats(self):
        self.intrusions = 0
        self.dwell_events = 0
        self.track_state.clear()
        self.track_last_seen.clear()

    def stats(self):
        zones = self._visible_zones()
        return {
            "enabled": self.enabled,
            "camera_id": self.camera_id,
            "zones": [z["name"] for z in zones],
            "zone_count": len(zones),
            "intrusions": self.intrusions,
            "dwell_events": self.dwell_events,
            "active_intrusions": len(self.active_zone_names()),
        }
