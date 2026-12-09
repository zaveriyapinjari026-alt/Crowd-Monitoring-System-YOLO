import cv2
import os
import time
import threading
from collections import deque
from utils.detector import CrowdDetector, crowd_level
from utils.database import add_analysis


class LiveCamera:
    """Webcam capture using the same YOLO person detector as image/video."""

    def __init__(self):
        self.detector = CrowdDetector()
        self.lock = threading.Lock()
        self.running, self.session = False, 0
        self._reset()

    def _reset(self):
        self.frame, self.boxes, self.hist = None, [], deque(maxlen=3)
        self.count = self.peak = self.total_alerts = 0
        self.fps = self.motion = 0.0
        self.error, self.threshold, self.last_log = None, 10, 0

    def start(self, threshold):
        self.stop()
        self._reset()
        self.threshold = max(1, int(threshold))

        candidates = []
        if os.name == "nt":
            candidates = [
                cv2.VideoCapture(0, cv2.CAP_DSHOW),
                cv2.VideoCapture(0)
            ]
        else:
            candidates = [cv2.VideoCapture(0)]

        cap = None
        for candidate in candidates:
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()

        if cap is None:
            self.error = (
                "Camera not available. Allow camera access and close other "
                "apps using the webcam."
            )
            return self.session

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self.session += 1
        self.running = True
        sid = self.session
        threading.Thread(target=self._capture, args=(cap, sid), daemon=True).start()
        threading.Thread(target=self._detect, args=(sid,), daemon=True).start()
        return sid

    def stop(self):
        was, self.running = self.running, False
        if was:
            time.sleep(0.15)

    def _alive(self, sid):
        return self.running and self.session == sid

    def _capture(self, cap, sid):
        n, t0 = 0, time.time()
        while self._alive(sid):
            ok, f = cap.read()
            if not ok:
                with self.lock:
                    self.error = "Camera stream lost. Please stop and start the camera again."
                self.running = False
                break

            with self.lock:
                self.frame = f

            n += 1
            elapsed = time.time() - t0
            if elapsed >= 1:
                self.fps = n / elapsed
                n, t0 = 0, time.time()

        cap.release()

    def _detect(self, sid):
        last_run = 0.0

        while self._alive(sid):
            with self.lock:
                f = None if self.frame is None else self.frame.copy()

            if f is None:
                time.sleep(0.05)
                continue

            # YOLO is faster than HOG; detect roughly 4 times per second.
            if time.time() - last_run < 0.25:
                time.sleep(0.03)
                continue

            dets = self.detector._detect(f, max_w=640)
            last_run = time.time()

            self.hist.append(len(dets))
            smooth = sorted(self.hist)[len(self.hist) // 2]

            with self.lock:
                self.boxes = dets
                self.count = smooth

            self.peak = max(self.peak, smooth)

            if smooth >= self.threshold and time.time() - self.last_log > 30:
                self.last_log = time.time()
                self.total_alerts += 1
                add_analysis(
                    "Live Webcam Session", "Live", smooth,
                    self.threshold, "ALERT"
                )

    def stats(self):
        return {
            "running": self.running,
            "count": self.count,
            "peak": self.peak,
            "fps": round(self.fps, 1),
            "motion": 0,
            "status": "ALERT" if self.count >= self.threshold else "NORMAL",
            "level": crowd_level(self.count, self.threshold),
            "enhanced": self.detector.enhanced,
            "alerts": self.total_alerts,
            "error": self.error,
        }

    def stream(self, sid):
        def pack(img):
            ok, buf = cv2.imencode(
                ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82]
            )
            if not ok:
                return b""
            return (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + buf.tobytes() + b"\r\n"
            )

        if not self.running:
            import numpy as np
            img = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(
                img, self.error or "Camera stopped", (30, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )
            yield pack(img)
            return

        try:
            while self._alive(sid):
                with self.lock:
                    f = None if self.frame is None else self.frame.copy()
                    boxes = list(self.boxes)
                    count = self.count
                    fps = self.fps

                if f is None:
                    time.sleep(0.03)
                    continue

                alert = count >= self.threshold
                col = (0, 0, 255) if alert else (0, 200, 0)

                for i, (x, y, w, h, score) in enumerate(boxes, 1):
                    cv2.rectangle(f, (x, y), (x + w, y + h), col, 2)
                    cv2.putText(
                        f, f"P{i} {score:.2f}", (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2
                    )

                cv2.rectangle(f, (0, 0), (f.shape[1], 36), (20, 30, 50), -1)
                label = "CROWD ALERT" if alert else "NORMAL"
                cv2.putText(
                    f, f"People: {count} | {label} | {fps:.0f} FPS",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2
                )

                if alert:
                    cv2.rectangle(
                        f, (0, 0), (f.shape[1] - 1, f.shape[0] - 1),
                        (0, 0, 255), 5
                    )

                yield pack(f)
                time.sleep(0.03)

        finally:
            if self.session == sid:
                self.stop()
