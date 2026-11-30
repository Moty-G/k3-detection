import os
import threading
from pathlib import Path
from urllib.parse import quote

import requests
import torch
from ultralytics import YOLO

import config

INFERENCE_LOCK = threading.Lock()
_DOWNLOAD_LOCK = threading.Lock()


def _normalize_hf_url(url):
    url = url.strip()
    if "huggingface.co/" in url and "/blob/" in url:
        return url.replace("/blob/", "/resolve/", 1)
    return url


def resolve_model_url(model_url=None, hf_repo_id=None, hf_filename=None):
    url = (model_url or os.getenv("MODEL_URL") or config.MODEL_URL or "").strip()
    if url:
        return _normalize_hf_url(url)

    repo_id = (hf_repo_id or os.getenv("HF_REPO_ID") or config.HF_REPO_ID or "").strip().strip("/")
    if repo_id:
        filename = (hf_filename or os.getenv("HF_FILENAME") or config.HF_FILENAME or config.MODEL_PATH.name).strip().lstrip("/")
        encoded_file = quote(filename, safe="/")
        return f"https://huggingface.co/{repo_id}/resolve/main/{encoded_file}"
    return ""


def ensure_model_file(model_path=config.MODEL_PATH, model_url=None, hf_repo_id=None, hf_filename=None, hf_token=None):
    target = Path(model_path)
    if target.is_file() and target.stat().st_size > 0:
        return target

    with _DOWNLOAD_LOCK:
        if target.is_file() and target.stat().st_size > 0:
            return target

        url = resolve_model_url(model_url=model_url, hf_repo_id=hf_repo_id, hf_filename=hf_filename)
        if not url:
            raise FileNotFoundError(
                f"Berkas model tidak ditemukan di '{target}'. "
                "Letakkan file model secara lokal atau atur secret/env 'HF_REPO_ID' (atau 'MODEL_URL') "
                "untuk mengunduh otomatis dari Hugging Face Hub."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(target.name + ".tmp")
        token = (hf_token or os.getenv("HF_TOKEN") or "").strip()
        headers = {"User-Agent": "k3-detection-streamlit"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as response:
                if response.status_code in (401, 403):
                    raise RuntimeError(
                        "Gagal mengunduh model (akses ditolak 401/403). "
                        "Jika repositori Hugging Face bersifat private, pastikan secret 'HF_TOKEN' sudah diisi."
                    )
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise RuntimeError(
                        "URL model mengembalikan halaman HTML, bukan berkas model (.pt). "
                        "Pastikan tautan Hugging Face menggunakan '/resolve/main/' bukan '/blob/main/'."
                    )

                written = 0
                with open(tmp_path, "wb") as out_file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out_file.write(chunk)
                            written += len(chunk)

                if written == 0:
                    raise RuntimeError("Berkas model yang diunduh kosong (0 byte).")

            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return target


def get_device():
    return 0 if torch.cuda.is_available() else "cpu"


def load_model(model_path=config.MODEL_PATH, model_url=None, hf_repo_id=None, hf_filename=None, hf_token=None):
    resolved_path = ensure_model_file(
        model_path=model_path,
        model_url=model_url,
        hf_repo_id=hf_repo_id,
        hf_filename=hf_filename,
        hf_token=hf_token,
    )
    return YOLO(str(resolved_path))


def reset_tracker(model):
    if getattr(model, "predictor", None) is not None and getattr(model.predictor, "trackers", None):
        del model.predictor.trackers


def detect_frame(model, frame, conf, imgsz, track=False):
    class_ids = [i for i, name in model.names.items() if name in config.MODEL_CLASSES]
    if not class_ids:
        raise ValueError(
            f"Model tidak memiliki kelas yang dibutuhkan ({', '.join(config.MODEL_CLASSES)})."
        )
    options = dict(conf=conf, imgsz=imgsz, classes=class_ids, device=get_device(), verbose=False)
    if track:
        result = model.track(frame, persist=True, **options)[0]
    else:
        result = model.predict(frame, **options)[0]

    detections = []
    boxes = result.boxes
    track_ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
    for box, cls, score, track_id in zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(), track_ids):
        detections.append({
            "box": [int(v) for v in box],
            "class_name": model.names[cls],
            "confidence": float(score),
            "track_id": track_id,
        })
    return detections
