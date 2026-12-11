import tempfile
from collections import Counter
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Deteksi Kondisi Jalan Tangerang Raya by Group Vision", page_icon="🛣️", layout="wide")

# Bobot keparahan buatan kelompok (heuristik), bukan standar resmi.
BOBOT = {"Jalan_Lobang": 3, "Jalan_Retak": 2, "Jalan_Tambalan": 1, "Jalan_Mulus": 0}


@st.cache_resource
def load_model():
    return YOLO("selected_model.pt")


model = load_model()

if "log" not in st.session_state:
    st.session_state.log = []


def hitung(result):
    return Counter(model.names[int(c)] for c in result.boxes.cls)


def skor(counts):
    return sum(BOBOT.get(k, 0) * v for k, v in counts.items())


def prioritas(s):
    if s >= 6:
        return "Tinggi"
    if s >= 3:
        return "Sedang"
    if s >= 1:
        return "Rendah"
    return "Baik"


def simpan(sumber, nama, counts, frames, lat, lon):
    row = {
        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Sumber": sumber,
        "Nama": nama,
        "Frame dianalisis": frames,
        "Lat": lat,
        "Lon": lon,
        "Skor keparahan": skor(counts),
        "Prioritas": prioritas(skor(counts)),
    }
    for k in BOBOT:
        row[k] = counts.get(k, 0)
    st.session_state.log.append(row)


def input_lokasi(key):
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude (opsional)", value=0.0, format="%.6f", key=f"lat{key}")
    lon = c2.number_input("Longitude (opsional)", value=0.0, format="%.6f", key=f"lon{key}")
    return (lat or None), (lon or None)


def tampil_hasil(image_rgb, nama, sumber, key, conf, iou, imgsz):
    r = model.predict(image_rgb, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    counts = hitung(r)
    c1, c2 = st.columns(2)
    c1.image(image_rgb, caption="Foto asli", use_container_width=True)
    c2.image(r.plot()[:, :, ::-1], caption="Hasil deteksi", use_container_width=True)
    if counts:
        st.write("Jumlah deteksi:", dict(counts))
        st.write(f"Skor keparahan: {skor(counts)} | Prioritas: {prioritas(skor(counts))}")
    else:
        st.info("Tidak ada objek terdeteksi. Coba turunkan confidence threshold.")
    lat, lon = input_lokasi(key)
    if st.button("Tambahkan ke rekap", key=f"btn{key}"):
        simpan(sumber, nama, counts, 1, lat, lon)
        st.success("Masuk ke rekap.")



st.title("Deteksi dan Klasifikasi Kondisi Jalan Tangerang Raya by Group Vision")
st.caption("Group Vision (07) | IS 794 Deep Learning | YOLO11n dengan transfer learning")
st.caption("Mario Meir Susilo (00000108939) | Frenki Satriajaya (00000106897) | Kennedy Chen (00000105674) | Brandon Andersen (00000110701)")

with st.sidebar:
    st.header("Pengaturan model")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU (NMS)", 0.1, 0.9, 0.5, 0.05)
    imgsz = st.selectbox("Ukuran input", [640, 800], index=0)
    st.markdown("**Bobot keparahan (heuristik)**")
    st.write(BOBOT)

tab1, tab2, tab3, tab4 = st.tabs(["Unggah foto", "Ambil foto", "Unggah video", "Rekap"])

with tab1:
    files = st.file_uploader("Unggah foto jalan", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="up_foto")
    for i, f in enumerate(files or []):
        st.subheader(f.name)
        img = np.array(Image.open(f).convert("RGB"))
        tampil_hasil(img, f.name, "Unggah foto", f"foto{i}", conf, iou, imgsz)

with tab2:
    st.write("Di HP, izinkan akses kamera pada browser.")
    shot = st.camera_input("Ambil foto jalan")
    if shot is not None:
        img = np.array(Image.open(shot).convert("RGB"))
        tampil_hasil(img, "foto_kamera", "Kamera foto", "cam", conf, iou, imgsz)

with tab3:
    vid = st.file_uploader("Unggah video jalan", type=["mp4", "mov", "avi", "mkv"], key="up_vid")
    stride = st.slider("Analisis setiap N frame", 1, 30, 5)
    lat_v, lon_v = input_lokasi("vid")
    if vid is not None and st.button("Proses video"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(vid.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps / stride, 1), (w, h))
        bar = st.progress(0.0)
        total_counts, n, idx, contoh = Counter(), 0, 0, []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                r = model.predict(frame, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
                total_counts += hitung(r)
                ann = r.plot()
                writer.write(ann)
                if len(contoh) < 6 and len(r.boxes) > 0:
                    contoh.append(ann[:, :, ::-1])
                n += 1
            idx += 1
            bar.progress(min(idx / total, 1.0))
        cap.release()
        writer.release()
        st.success(f"Selesai. {n} frame dianalisis.")
        st.write("Total deteksi:", dict(total_counts))
        if contoh:
            st.image(contoh, caption=[f"Contoh {i+1}" for i in range(len(contoh))], width=300)
        with open(out_path, "rb") as fh:
            st.download_button("Unduh video hasil", fh.read(), "hasil_deteksi.mp4", "video/mp4")
        simpan("Video", vid.name, total_counts, n, lat_v, lon_v)
        st.info("Hasil video otomatis masuk ke rekap.")

with tab4:
    st.subheader("Rekap sesuai tujuan penelitian")
    if not st.session_state.log:
        st.info("Belum ada data. Analisis foto, video, atau ambil foto, lalu tambahkan ke rekap.")
    else:
        df = pd.DataFrame(st.session_state.log)
        total = df[list(BOBOT)].sum()

        n_sesi = len(df)
        n_tinggi = int((df["Prioritas"] == "Tinggi").sum())
        n_sedang = int((df["Prioritas"] == "Sedang").sum())
        rusak = int(total["Jalan_Lobang"] + total["Jalan_Retak"] + total["Jalan_Tambalan"])
        ringkas = (
            f"Dari {n_sesi} kali analisis, model menemukan {rusak} titik kerusakan jalan. "
            f"Sebanyak {n_tinggi} lokasi masuk prioritas tinggi dan {n_sedang} lokasi prioritas sedang. "
        )
        if n_tinggi:
            ringkas += "Lokasi prioritas tinggi sebaiknya diperiksa dan diperbaiki lebih dahulu."
        else:
            ringkas += "Belum ada lokasi yang butuh perbaikan mendesak."
        st.info(ringkas)

        st.markdown("**Tujuan 1: deteksi 4 kondisi jalan secara otomatis**")
        k = st.columns(4)
        for col, nama in zip(k, BOBOT):
            col.metric(nama, int(total[nama]))
        st.bar_chart(total)

        st.markdown("**Tujuan 2: prioritas perbaikan berbasis lokasi**")
        st.dataframe(df.sort_values("Skor keparahan", ascending=False), use_container_width=True)
        peta = df.dropna(subset=["Lat", "Lon"]).rename(columns={"Lat": "lat", "Lon": "lon"})
        if not peta.empty:
            st.map(peta[["lat", "lon"]])
        else:
            st.caption("Isi latitude dan longitude agar titik muncul di peta.")

        st.markdown("**Tujuan 3: model ringan untuk perangkat mobile**")
        st.write("YOLO11n, bobot sekitar 5,2 MB. Hasil tes di notebook: mAP@50 65,41%, F1 65,78%.")

        st.download_button("Unduh rekap (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "rekap_kondisi_jalan.csv", "text/csv")
        if st.button("Kosongkan rekap"):
            st.session_state.log = []
            st.rerun()