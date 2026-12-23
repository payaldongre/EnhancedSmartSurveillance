"""Camera configuration for the surveillance dashboard.

Edit the CAMERAS list below to add or remove cameras, then just run
``python app.py`` — no ``set`` command and no environment variable needed.

Each entry is a dict:

    "id"     : short label shown on the dashboard camera tab (must be unique)
    "source" : 0/1/...            -> local USB / onboard camera index
               "http://.../video" -> IP camera or phone running an
                                     "IP Webcam" style app
               "rtsp://user:pass@host:554/stream1" -> RTSP camera
               "samples/clip.mp4"  -> a recorded video file
    "width"  : optional capture width  (defaults to CAMERA_WIDTH, 640)
    "height" : optional capture height (defaults to CAMERA_HEIGHT, 480)

How multiple cameras behave on the one dashboard:

* The FIRST entry is the primary camera; it is the feed served at
  ``/video_feed`` and the default shown by the dashboard.
* EVERY entry runs the full AI pipeline on its own (YOLO person tracking,
  pose/behaviour analysis, ANPR, vehicle & face detection, virtual fence,
  night vision). Each pipeline has its own models and trackers, so track IDs
  and alerts never mix between cameras. Every camera also has its own virtual
  fence zones, drawn on that camera's live video.
* CPU load grows with each camera (each runs its own models). Add extra
  cameras when the machine has enough CPU/GPU capacity for them.
"""

CAMERAS = [
    # Primary camera — runs the full AI pipeline and feeds the dashboard.
    {"id": "Cam_1", "source": 0, "width": 640, "height": 480},

    # --- Add more cameras below as needed, then restart `python app.py`. ---
    # Each one shows up as an extra tab on the dashboard (live view, no AI).
    {"id": "phone",    "source": "http://192.168.1.2:8080/video"},
    # {"id": "gate",     "source": "rtsp://admin:pass@192.168.1.60:554/stream1"},
    # {"id": "backyard", "source": 1},
    # {"id": "clip",     "source": "samples/demo.mp4"},
]
