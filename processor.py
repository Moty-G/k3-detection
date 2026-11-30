import tempfile
from pathlib import Path

import cv2
import imageio
import numpy as np

import config
from detector import INFERENCE_LOCK, detect_frame, reset_tracker
from rules import evaluate_ppe, update_temporal


def draw_workers(frame, workers):
    for worker in workers:
        x1, y1, x2, y2 = worker["box"]
        color = config.STATUS_COLORS[worker["status"]]
        label = config.STATUS_LABELS[worker["status"]]
        if worker["reason"]:
            label += f" - {config.REASON_LABELS[worker['reason']]}"
        if worker["track_id"] is not None:
            label = f"#{worker['track_id']} {label}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(y1 - text_h - 8, 0)), (x1 + text_w + 6, max(y1, text_h + 8)), color, -1)
        cv2.putText(frame, label, (x1 + 3, max(y1 - 5, text_h + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def ensure_even_dimensions(frame):
    height, width = frame.shape[:2]
    pad_bottom = height % 2
    pad_right = width % 2
    if pad_bottom or pad_right:
        return cv2.copyMakeBorder(frame, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE)
    return frame


def encode_evidence(frame_bgr):
    height, width = frame_bgr.shape[:2]
    image = frame_bgr
    if width > config.EVIDENCE_MAX_WIDTH:
        scale = config.EVIDENCE_MAX_WIDTH / width
        image = cv2.resize(frame_bgr, (config.EVIDENCE_MAX_WIDTH, max(int(height * scale), 1)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), config.EVIDENCE_JPEG_QUALITY])
    if not ok:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return encoded.tobytes()


def build_summary(total_frames, workers_seen, safe_count, unsafe_count, violation_count):
    return {
        "total_frames": total_frames,
        "persons": workers_seen,
        "safe": safe_count,
        "unsafe": unsafe_count,
        "violations": violation_count,
    }


def to_violation(worker, video_time, evidence_image):
    return {
        "video_time": round(video_time, 1),
        "track_id": worker["track_id"],
        "violation_type": worker["reason"],
        "confidence": round(worker["confidence"], 2),
        "evidence_image": evidence_image,
    }


def process_image(image_bytes, model, settings):
    frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Berkas gambar rusak atau tidak dapat dibaca.")

    with INFERENCE_LOCK:
        detections = detect_frame(model, frame, settings["confidence"], settings["imgsz"])
    workers = evaluate_ppe(detections, settings["required_ppe"])
    annotated = draw_workers(frame, workers)

    unsafe = [w for w in workers if w["status"] == "unsafe"]
    evidence_bytes = encode_evidence(annotated) if unsafe else None
    violations = [to_violation(w, 0.0, evidence_bytes) for w in unsafe]
    summary = build_summary(1, len(workers), len(workers) - len(unsafe), len(unsafe), len(violations))
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), summary, violations


def process_video(video_path, model, settings, on_progress=None):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Berkas video rusak atau tidak dapat dibaca.")

    raw_fps = capture.get(cv2.CAP_PROP_FPS)
    fps = float(raw_fps) if np.isfinite(raw_fps) and 0 < raw_fps <= 240 else 25.0
    total_frames = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
    stride = max(int(settings["frame_stride"]), 1)
    max_gap_sec = max(1.5, (stride / fps) * 3.0)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_file:
        output_path = temp_file.name

    writer = None
    state = {}
    seen_ids, confirmed_unsafe_ids, violations = set(), set(), []
    max_detected_in_frame = 0
    frame_index = 0
    processed = 0

    try:
        writer = imageio.get_writer(
            output_path,
            fps=max(fps / stride, 1.0),
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=2,
        )
        with INFERENCE_LOCK:
            reset_tracker(model)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % stride == 0:
                    video_time = frame_index / fps
                    detections = detect_frame(model, frame, settings["confidence"], settings["imgsz"], track=True)
                    workers = evaluate_ppe(detections, settings["required_ppe"])
                    new_violations = update_temporal(
                        workers,
                        video_time,
                        state,
                        settings["confirm_seconds"],
                        settings["cooldown_seconds"],
                        max_gap_sec=max_gap_sec,
                    )

                    annotated = draw_workers(frame, workers)
                    if new_violations:
                        evidence_bytes = encode_evidence(annotated)
                        for worker in new_violations:
                            violations.append(to_violation(worker, video_time, evidence_bytes))
                            if worker["track_id"] is not None:
                                confirmed_unsafe_ids.add(worker["track_id"])

                    max_detected_in_frame = max(max_detected_in_frame, len(workers))
                    for worker in workers:
                        if worker["track_id"] is not None:
                            seen_ids.add(worker["track_id"])

                    even_frame = ensure_even_dimensions(annotated)
                    writer.append_data(cv2.cvtColor(even_frame, cv2.COLOR_BGR2RGB))
                    processed += 1
                frame_index += 1
                if on_progress:
                    on_progress(frame_index, max(total_frames, frame_index))
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
            writer = None
        Path(output_path).unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        if writer is not None:
            writer.close()

    output_file = Path(output_path)
    if processed == 0 or not output_file.exists() or output_file.stat().st_size == 0:
        output_file.unlink(missing_ok=True)
        raise ValueError("Video tidak berisi frame yang dapat diproses.")

    if seen_ids:
        persons_count = len(seen_ids)
        unsafe_count = len(confirmed_unsafe_ids & seen_ids)
        safe_count = persons_count - unsafe_count
    else:
        persons_count = max_detected_in_frame
        unsafe_count = 0
        safe_count = persons_count

    summary = build_summary(frame_index, persons_count, safe_count, unsafe_count, len(violations))
    return output_path, summary, violations
