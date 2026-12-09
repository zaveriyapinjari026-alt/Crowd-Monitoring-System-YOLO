import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


def crowd_level(count, threshold):
    r = count / max(threshold, 1)
    return "CRITICAL" if r >= 1 else "HIGH" if r >= 0.8 else "MODERATE" if r >= 0.5 else "LOW"


class CrowdDetector:
    """YOLO-based person detector shared by image, video and webcam analysis.

    Uses a pre-trained YOLO model, so no project-specific dataset is required.
    Only the COCO 'person' class (class 0) is counted.
    """

    def __init__(self, model_name="yolo11n.pt", confidence=0.45, iou=0.50):
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics is not installed. Run: pip install ultralytics"
            )

        self.model_name = model_name
        self.confidence = float(confidence)
        self.iou = float(iou)

        # The first run downloads the small pre-trained model automatically.
        self.model = YOLO(model_name)
        self.enhanced = False

    @staticmethod
    def enhance(frame):
        """Improve very dark frames before detection."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) >= 90:
            return frame, False

        l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR), True

    def _detect(self, frame, max_w=960):
        frame, self.enhanced = self.enhance(frame)

        h, w = frame.shape[:2]
        scale = 1.0
        if w > max_w:
            scale = max_w / w
            frame_for_model = cv2.resize(
                frame, (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )
        else:
            frame_for_model = frame

        results = self.model.predict(
            source=frame_for_model,
            conf=self.confidence,
            iou=self.iou,
            classes=[0],          # COCO class 0 = person
            verbose=False
        )

        detections = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None:
            return detections

        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            score = float(box.conf[0].cpu().item())

            x1, y1, x2, y2 = [float(v) for v in xyxy]
            if scale != 1.0:
                x1, y1, x2, y2 = [v / scale for v in (x1, y1, x2, y2)]

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(w - 1, int(x2))
            y2 = min(h - 1, int(y2))

            bw, bh = x2 - x1, y2 - y1
            # Reject tiny regions that are unlikely to be a complete person.
            if bw < 18 or bh < 35:
                continue

            detections.append((x1, y1, bw, bh, score))

        return detections

    def detect_frame(self, frame, threshold=10):
        detections = self._detect(frame.copy())
        out = frame.copy()

        alert = len(detections) >= threshold
        box_color = (0, 0, 255) if alert else (30, 180, 255)

        for i, (x, y, w, h, score) in enumerate(detections, 1):
            cv2.rectangle(out, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(
                out, f"P{i} {score:.2f}", (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2
            )

        return {
            "frame": out,
            "count": len(detections),
            "detections": detections
        }

    def detect_image(self, frame, threshold=10):
        result = self.detect_frame(frame, threshold)
        status = "ALERT" if result["count"] >= threshold else "NORMAL"
        label = f"People: {result['count']} | {status}"

        cv2.rectangle(result["frame"], (10, 10), (430, 58), (20, 30, 50), -1)
        cv2.putText(
            result["frame"], label, (22, 43),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )
        return result
