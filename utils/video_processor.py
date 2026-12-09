import subprocess
import cv2
import numpy as np
import os

# YOLO is considerably faster than the old HOG scan, so we can process more frames.
PROCESS_EVERY = 2
MAX_WIDTH = 960


def _to_browser_mp4(src, dst):
    """Re-encode to H.264 so Chrome/Edge can play the processed video."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-i", src,
            "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an", dst
        ]
        r = subprocess.run(cmd, capture_output=True)
        return r.returncode == 0
    except Exception:
        return False


def process_video(input_path, output_path, detector, threshold=10):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    scale = min(1.0, MAX_WIDTH / width)
    out_w = max(2, int(width * scale) // 2 * 2)
    out_h = max(2, int(height * scale) // 2 * 2)

    raw_path = output_path + ".raw.mp4"
    writer = cv2.VideoWriter(
        raw_path, cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (out_w, out_h)
    )
    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create the processed video.")

    counts, i, last = [], 0, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1

        if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        if last is None or i % PROCESS_EVERY == 0:
            last = detector.detect_frame(frame, threshold)
            counts.append(last["count"])

        out = frame.copy()
        if last:
            alert = last["count"] >= threshold
            box_color = (0, 0, 255) if alert else (30, 180, 255)
            for n, (x, y, w, h, score) in enumerate(last["detections"], 1):
                cv2.rectangle(out, (x, y), (x + w, y + h), box_color, 2)
                cv2.putText(
                    out, f"P{n} {score:.2f}", (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2
                )

            status = "CROWD ALERT" if alert else "NORMAL"
            cv2.rectangle(out, (10, 10), (430, 56), (20, 30, 50), -1)
            cv2.putText(
                out, f"People: {last['count']} | {status}",
                (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2
            )

        writer.write(out)

    cap.release()
    writer.release()

    if _to_browser_mp4(raw_path, output_path):
        os.remove(raw_path)
    else:
        os.replace(raw_path, output_path)

    if not counts:
        counts = [0]

    return {
        "frames": i,
        "max_count": int(max(counts)),
        "average_count": round(float(np.mean(counts)), 2)
    }
