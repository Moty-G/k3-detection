import os
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

import config
from detector import load_model
from processor import process_image, process_video

st.set_page_config(page_title="Deteksi K3 Konstruksi", layout="wide")


def get_secret(key, default=""):
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model(
        model_path=config.MODEL_PATH,
        model_url=get_secret("MODEL_URL"),
        hf_repo_id=get_secret("HF_REPO_ID"),
        hf_filename=get_secret("HF_FILENAME"),
        hf_token=get_secret("HF_TOKEN"),
    )


def read_settings(kind=None):
    st.sidebar.header("Parameter Deteksi")
    ppe_label = st.sidebar.selectbox(
        "APD wajib",
        list(config.REQUIRED_PPE_OPTIONS),
        help="Pilih perlengkapan keselamatan yang wajib dikenakan pekerja di area kerja.",
    )
    video_disabled = kind == "image"
    with st.sidebar.expander("Pengaturan Lanjutan", expanded=False):
        confidence = st.slider(
            "Confidence minimum",
            0.1,
            0.9,
            config.DEFAULT_CONFIDENCE,
            0.05,
            help="Ambang keyakinan minimum model. Nilai lebih tinggi mengurangi salah deteksi, nilai lebih rendah lebih sensitif.",
        )
        st.divider()
        st.caption("Pengaturan khusus video" + (" (nonaktif untuk gambar)" if video_disabled else ""))
        confirm_seconds = st.number_input(
            "Durasi konfirmasi (detik)",
            0.0,
            30.0,
            config.DEFAULT_CONFIRM_SECONDS,
            0.5,
            disabled=video_disabled,
            help="Lama status tidak aman harus bertahan terus-menerus sebelum dicatat sebagai pelanggaran.",
        )
        cooldown_seconds = st.number_input(
            "Cooldown (detik)",
            1.0,
            120.0,
            config.DEFAULT_COOLDOWN_SECONDS,
            1.0,
            disabled=video_disabled,
            help="Jeda minimum sebelum pekerja yang sama dicatat melanggar kembali.",
        )
        speed_label = st.selectbox(
            "Mode proses video",
            list(config.SPEED_PRESETS),
            disabled=video_disabled,
            help="Seimbang: 1 dari 2 frame; Cepat: 1 dari 4 frame (lebih ringan di CPU); Akurat: semua frame.",
        )
    return {
        "confidence": confidence,
        "confirm_seconds": confirm_seconds,
        "cooldown_seconds": cooldown_seconds,
        "frame_stride": config.SPEED_PRESETS[speed_label],
        "imgsz": config.DEFAULT_IMGSZ,
        "required_ppe": config.REQUIRED_PPE_OPTIONS[ppe_label],
    }


def validate_upload(uploaded):
    extension = Path(uploaded.name).suffix.lower().lstrip(".")
    if extension not in config.IMAGE_TYPES + config.VIDEO_TYPES:
        return None, "Format berkas tidak didukung."
    if uploaded.size > config.MAX_UPLOAD_MB * 1024 * 1024:
        return None, f"Ukuran berkas melebihi {config.MAX_UPLOAD_MB} MB."
    return ("image" if extension in config.IMAGE_TYPES else "video"), None


def run_video(uploaded, model, settings):
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(uploaded.getbuffer())
        input_path = temp_file.name

    progress = st.progress(0.0, text="Memproses video...")
    output_path = None

    def on_progress(current, total):
        progress.progress(min(current / total, 1.0), text=f"Frame ke-{current} dari {total}")

    try:
        output_path, summary, violations = process_video(input_path, model, settings, on_progress)
        with open(output_path, "rb") as video_file:
            video_bytes = video_file.read()
        return video_bytes, summary, violations
    finally:
        progress.empty()
        Path(input_path).unlink(missing_ok=True)
        if output_path:
            Path(output_path).unlink(missing_ok=True)


def show_alert(violations):
    if not violations:
        return
    st.error(f"PERINGATAN: {len(violations)} pelanggaran APD terkonfirmasi!")


def show_result(result):
    if result["kind"] == "image":
        st.image(result["media"], caption="Hasil deteksi", width="stretch")
        st.download_button("Unduh gambar hasil", result["download"], "hasil_deteksi.png", "image/png")
    else:
        st.video(result["media"])
        st.download_button("Unduh video hasil", result["media"], "hasil_deteksi.mp4", "video/mp4")

    summary = result["summary"]
    columns = st.columns(5)
    columns[0].metric("Total frame", summary["total_frames"])
    columns[1].metric("Orang terdeteksi", summary["persons"])
    columns[2].metric("Aman", summary["safe"])
    columns[3].metric("Tidak Aman", summary["unsafe"])
    columns[4].metric("Total pelanggaran", summary["violations"])

    if summary["persons"] == 0:
        st.info("Tidak ada orang terdeteksi.")


def show_violations(violations, kind):
    if not violations:
        return
    st.subheader("Daftar & Bukti Pelanggaran")
    if kind == "image":
        table = pd.DataFrame([{
            "Pekerja": f"#{idx}",
            "Jenis pelanggaran": config.REASON_LABELS[v["violation_type"]],
            "Confidence": v["confidence"],
        } for idx, v in enumerate(violations, start=1)])
        st.dataframe(table, width="stretch", hide_index=True)
        return

    table = pd.DataFrame([{
        "Waktu video (detik)": v["video_time"],
        "ID pekerja": v["track_id"],
        "Jenis pelanggaran": config.REASON_LABELS[v["violation_type"]],
        "Confidence": v["confidence"],
    } for v in violations])
    st.dataframe(table, width="stretch", hide_index=True)

    columns = st.columns(3)
    for index, violation in enumerate(violations):
        worker_label = f" #{violation['track_id']}" if violation["track_id"] is not None else ""
        caption = f"{violation['video_time']} s{worker_label} - {config.REASON_LABELS[violation['violation_type']]}"
        columns[index % 3].image(violation["evidence_image"], caption=caption, width="stretch")


st.title("Sistem Deteksi Keselamatan Kerja (K3) Konstruksi")
st.caption("Unggah gambar atau video untuk memeriksa kelengkapan helm dan rompi keselamatan pekerja.")

uploaded = st.file_uploader("1. Unggah gambar atau video", type=config.IMAGE_TYPES + config.VIDEO_TYPES)

upload_id = f"{uploaded.name}:{uploaded.size}" if uploaded else None
if upload_id != st.session_state.get("upload_id"):
    st.session_state["upload_id"] = upload_id
    st.session_state.pop("result", None)

kind, error = (None, None)
if uploaded:
    kind, error = validate_upload(uploaded)
    if error:
        st.error(error)

settings = read_settings(kind)

if st.button("Proses", type="primary", disabled=kind is None):
    try:
        with st.spinner("Memuat model deteksi (mengunduh otomatis jika belum tersedia)..."):
            model = get_model()
        if kind == "image":
            with st.spinner("Memproses gambar..."):
                image, summary, violations = process_image(uploaded.getvalue(), model, settings)
                ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise RuntimeError("Gagal menyandikan gambar hasil deteksi.")
                download = encoded.tobytes()
            st.session_state["result"] = {
                "kind": kind,
                "media": image,
                "download": download,
                "summary": summary,
                "violations": violations,
            }
        else:
            video_bytes, summary, violations = run_video(uploaded, model, settings)
            st.session_state["result"] = {
                "kind": kind,
                "media": video_bytes,
                "summary": summary,
                "violations": violations,
            }
    except Exception as exc:
        st.error(f"Gagal memproses: {exc}")
        st.session_state.pop("result", None)

result = st.session_state.get("result")
if result:
    show_alert(result["violations"])
    show_result(result)
    show_violations(result["violations"], result["kind"])
