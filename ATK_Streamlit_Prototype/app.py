from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


# ============================================================
# Konfigurasi aplikasi
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
IMAGE_SIZE = 256

CLASS_NAMES = ["Pemotong", "Pensil", "Pulpen", "Spidol", "Tipe-X"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

MODEL_FILES = {
    "EfficientNet-B0": MODEL_DIR / "best_model_EfficientNetB0_Baseline.pth",
    "EfficientNet-B0-CBAM": MODEL_DIR / "best_model_EfficientNetB0_CBAM.pth",
    "ResNet-18": MODEL_DIR / "best_model_ResNet18.pth",
}

MODEL_INTERNAL_NAMES = {
    "EfficientNet-B0": "EfficientNetB0_Baseline",
    "EfficientNet-B0-CBAM": "ATK_EfficientNetB0_CBAM",
    "ResNet-18": "ResNet18_Comparator",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# Definisi CBAM (harus sama dengan notebook training)
# ============================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size,
            padding=kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.max(x, dim=1, keepdim=True)[0]
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(combined))
        return x * attention


class CBAM(nn.Module):
    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        spatial_kernel: int = 7,
    ):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# ============================================================
# Arsitektur model (dibuat sama dengan notebook training)
# ============================================================

class EfficientNetB0Baseline(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        # weights=None: bobot pretrained tidak perlu diunduh karena
        # checkpoint penelitian akan mengisi seluruh state_dict.
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


class EfficientNetB0CBAM(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.cbam = CBAM(channels=in_features)
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = self.cbam(x)
        x = F.adaptive_avg_pool2d(x, output_size=1)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


class ResNet18Comparator(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


def create_model(model_label: str) -> nn.Module:
    if model_label == "EfficientNet-B0":
        return EfficientNetB0Baseline(num_classes=len(CLASS_NAMES))
    if model_label == "EfficientNet-B0-CBAM":
        return EfficientNetB0CBAM(num_classes=len(CLASS_NAMES))
    if model_label == "ResNet-18":
        return ResNet18Comparator(num_classes=len(CLASS_NAMES))
    raise ValueError(f"Model tidak dikenal: {model_label}")


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Kompatibilitas dengan PyTorch versi lama yang belum memiliki
        # argumen weights_only.
        return torch.load(path, map_location="cpu")


@st.cache_resource(show_spinner="Memuat model...")
def load_model(model_label: str) -> nn.Module:
    checkpoint_path = MODEL_FILES[model_label]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {checkpoint_path}"
        )

    checkpoint = safe_torch_load(checkpoint_path)

    saved_classes = checkpoint.get("class_names")
    if saved_classes != CLASS_NAMES:
        raise ValueError(
            f"Urutan kelas checkpoint tidak sesuai. "
            f"Checkpoint: {saved_classes}; aplikasi: {CLASS_NAMES}"
        )

    model = create_model(model_label)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    return model


# ============================================================
# Grad-CAM
# ============================================================

def get_target_layer(model: nn.Module, model_label: str) -> nn.Module:
    if model_label == "EfficientNet-B0":
        return model.backbone.features[-1]
    if model_label == "EfficientNet-B0-CBAM":
        return model.cbam
    if model_label == "ResNet-18":
        return model.backbone.layer4[-1]
    raise ValueError(f"Target layer belum didefinisikan untuk {model_label}")


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, gradient):
        self.gradients = gradient

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
    ) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        # Pastikan gradien aktif meskipun pemanggil berada pada inference context.
        with torch.enable_grad():
            logits = self.model(input_tensor)
            score = logits[:, target_class].sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM tidak memperoleh aktivasi/gradien. "
                "Periksa target layer dan implementasi model."
            )

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()

    def close(self):
        self.handle.remove()


def make_gradcam(
    model: nn.Module,
    model_label: str,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    gradcam = GradCAM(model, get_target_layer(model, model_label))
    try:
        return gradcam.generate(input_tensor, target_class)
    finally:
        gradcam.close()
        model.zero_grad(set_to_none=True)


def colorize_cam(cam: np.ndarray) -> np.ndarray:
    # Matplotlib colormap menghasilkan RGB float [0, 1].
    import matplotlib

    return matplotlib.colormaps["jet"](cam)[..., :3]


def infer_one(
    model_label: str,
    image_tensor: torch.Tensor,
    target_choice: str,
) -> Dict:
    model = load_model(model_label)
    input_batch = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_batch)
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    predicted_index = int(np.argmax(probabilities))
    target_index = (
        predicted_index
        if target_choice == "Prediksi model"
        else CLASS_TO_IDX[target_choice]
    )

    cam = make_gradcam(model, model_label, input_batch, target_index)

    return {
        "model": model_label,
        "prediction": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": probabilities,
        "target_class": CLASS_NAMES[target_index],
        "cam": cam,
    }


# ============================================================
# Antarmuka Streamlit — Dashboard ATK
# ============================================================

st.set_page_config(
    page_title="ATK Vision | Klasifikasi Citra",
    page_icon="ATK",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tema visual: navy, teal, dan latar terang.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    /*
       Warna dasar, warna teks, sidebar, dan widget dikelola oleh theme
       bawaan Streamlit. CSS di bawah hanya mengatur elemen dekoratif.
       Jangan menetapkan background atau warna teks global di sini.
    */
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1450px; }
    .hero {
        background: linear-gradient(120deg, #12213d 0%, #1b3b5d 58%, #087e83 100%);
        border-radius: 22px; padding: 28px 32px; color: white;
        margin-bottom: 22px; box-shadow: 0 12px 28px rgba(17,39,68,.13);
    }
    .hero-kicker { color: #a9e7e1; font-size: .78rem; font-weight: 800;
        letter-spacing: .13em; text-transform: uppercase; }
    .hero-title { color: white; font-size: 2rem; font-weight: 800;
        line-height: 1.15; margin: 7px 0 8px 0; }
    .hero-sub { color: #e0ebf7; font-size: .98rem; max-width: 850px; }
    .section-heading { font-size: 1.17rem; font-weight: 800;
        margin: 8px 0 12px 0; }
    .muted { color: inherit; opacity: .72; font-size: .88rem; }
    .soft-card {
        background: transparent;
        color: inherit;
        border: 1px solid rgba(128, 145, 166, .32);
        border-radius: 16px;
        padding: 17px 18px;
        box-shadow: 0 4px 14px rgba(21,42,70,.045);
        height: 100%;
    }
    .metric-label { color: inherit; opacity: .72;
        font-size: .78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: .06em; }
    .metric-value { color: inherit; font-size: 1.35rem; font-weight: 800;
        margin-top: 5px; }
    .metric-note { color: inherit; opacity: .72;
        font-size: .78rem; margin-top: 3px; }
    .upload-panel {
        background: transparent;
        border: 1px dashed rgba(128, 145, 166, .55);
        border-radius: 18px;
        padding: 18px 20px;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #087e83, #0b9690);
        border: 0; border-radius: 11px; min-height: 46px; font-weight: 800;
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 10px;
    }
    [data-testid="stMetric"] {
        background: transparent;
        border: 1px solid rgba(128, 145, 166, .32);
        padding: 14px 16px;
        border-radius: 14px;
    }
    [data-testid="stProgressBar"] > div > div { background: #0b9690; }
    div[data-testid="stAlert"] { border-radius: 12px; }
    hr { border-color: var(--border-color, #e5ebf2); }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown("## ATK Vision")
    st.caption("Sistem klasifikasi citra alat tulis kantor")
    st.markdown("---")
    st.markdown("### Pengaturan inferensi")

    run_mode = st.radio(
        "Mode analisis",
        ["Satu model", "Bandingkan 3 model"],
        help="Pilih satu model atau jalankan ketiga model pada gambar yang sama.",
    )

    if run_mode == "Satu model":
        selected_model = st.selectbox("Model", list(MODEL_FILES.keys()))
    else:
        selected_model = None
        st.info("Ketiga model akan dijalankan secara berurutan.")

    target_choice = st.selectbox(
        "Kelas target Grad-CAM",
        ["Prediksi model"] + CLASS_NAMES,
        help=(
            "Prediksi model: visualisasi menjelaskan kelas hasil prediksi. "
            "Pilih kelas lain untuk memeriksa aktivasi terhadap kelas tersebut."
        ),
    )

    st.markdown("---")
    st.caption("Prototipe penelitian • Inferensi lokal")

# Header utama
st.markdown(
    """
    <div class="hero">
      <div class="hero-title">Klasifikasi Citra Alat Tulis Kantor</div>
      <div class="hero-sub">
        Analisis gambar ATK menggunakan EfficientNet-B0, EfficientNet-B0-CBAM,
        dan ResNet-18, dilengkapi skor probabilitas kelas serta visualisasi Grad-CAM.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Ringkasan model
model_cols = st.columns(3)
model_descriptions = [
    ("EfficientNet-B0", "Arsitektur EfficientNet dengan pendekatan compound scaling."),
    ("EfficientNet-B0-CBAM", "EfficientNet-B0 dengan perhatian kanal dan spasial."),
    ("ResNet-18", "Arsitektur residual dengan skip connection."),
]
for col, (name, description) in zip(model_cols, model_descriptions):
    with col:
        st.markdown(
            f"""
            <div class="soft-card">
              <div style="font-weight:800;color:inherit;font-size:1rem">{name}</div>
              <div class="muted" style="margin-top:7px">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
st.markdown("### 01 · Masukkan gambar")

left, right = st.columns([1.35, 0.85], gap="large")
with left:
    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Pilih gambar ATK",
        type=["jpg", "jpeg", "png", "webp"],
        help="Format yang didukung: JPG, JPEG, PNG, dan WEBP.",
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown(
        """
        <div class="soft-card">
          <div class="metric-label">Kategori yang dikenali</div>
          <div style="font-weight:800;color:inherit;font-size:1.05rem;margin:8px 0">
            5 kelas ATK
          </div>
          <div class="muted">
            Pemotong · Pensil · Pulpen · Spidol · Tipe-X
          </div>
          <hr>
          <div class="muted">
            Gambar akan diubah ke RGB, diubah ukurannya menjadi 256 × 256 piksel,
            lalu dinormalisasi menggunakan statistik ImageNet.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if uploaded_file is None:
    st.info("Unggah gambar terlebih dahulu. Hasil prediksi dan Grad-CAM akan muncul setelah analisis dijalankan.")
    st.stop()

try:
    original_image = Image.open(uploaded_file).convert("RGB")
    image_tensor = EVAL_TRANSFORM(original_image)
except Exception as exc:
    st.error(f"Gambar tidak dapat dibaca. Periksa format berkas. Detail: {exc}")
    st.stop()

preview_col, details_col = st.columns([1, 1.2], gap="large")
with preview_col:
    st.image(original_image, caption="Pratinjau gambar yang diunggah", use_container_width=True)
with details_col:
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.markdown("**Informasi berkas**")
    st.write(f"Nama: `{uploaded_file.name}`")
    st.write(f"Dimensi asli: **{original_image.width} × {original_image.height} piksel**")
    st.write(f"Ukuran berkas: **{uploaded_file.size / 1024:.1f} KB**")
    st.write(f"Mode warna setelah konversi: **RGB**")
    st.markdown("</div>", unsafe_allow_html=True)

action_col, reset_col = st.columns([3, 1])
with action_col:
    run_clicked = st.button("Jalankan analisis", type="primary", use_container_width=True)
with reset_col:
    if st.button("Hapus hasil", use_container_width=True):
        for key in ["atk_results", "atk_original", "atk_filename"]:
            st.session_state.pop(key, None)
        st.rerun()

if run_clicked:
    model_labels = (
        [selected_model] if run_mode == "Satu model" else list(MODEL_FILES.keys())
    )
    results = []
    progress = st.progress(0, text="Menyiapkan model...")
    try:
        for index, model_label in enumerate(model_labels):
            with st.spinner(f"Menjalankan {model_label}..."):
                result = infer_one(model_label, image_tensor, target_choice)
                results.append(result)
            progress.progress(
                (index + 1) / len(model_labels),
                text=f"{model_label} selesai",
            )
        st.session_state["atk_results"] = results
        st.session_state["atk_original"] = np.asarray(
            original_image.resize((IMAGE_SIZE, IMAGE_SIZE))
        )
        st.session_state["atk_filename"] = uploaded_file.name
        progress.empty()
        st.success("Analisis berhasil diselesaikan.")
    except Exception as exc:
        progress.empty()
        st.error(f"Analisis gagal dijalankan: {exc}")
        st.stop()

# Hasil tersimpan untuk tetap tampil saat Streamlit melakukan rerun.
if "atk_results" in st.session_state:
    results = st.session_state["atk_results"]
    original_array = st.session_state["atk_original"]

    st.markdown("---")
    st.markdown("### 02 · Ringkasan hasil klasifikasi")
    st.caption(f"Hasil inferensi untuk berkas: {st.session_state.get('atk_filename', 'gambar terunggah')}")

    metric_cols = st.columns(len(results))
    for col, result in zip(metric_cols, results):
        with col:
            st.markdown('<div class="soft-card">', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">{result["model"]}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="metric-value">{result["prediction"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="metric-note">Confidence softmax · {result["confidence"] * 100:.2f}%</div>',
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

    if len(results) == 3:
        best_result = max(results, key=lambda item: item["confidence"])
        st.info(
            f"Confidence tertinggi pada gambar ini dihasilkan oleh **{best_result['model']}** "
            f"dengan prediksi **{best_result['prediction']}** ({best_result['confidence'] * 100:.2f}%). "
            "Perbandingan confidence bukan pengganti evaluasi akurasi pada test set."
        )

    tab_prob, tab_cam, tab_notes = st.tabs(
        ["Probabilitas kelas", "Explainable AI · Grad-CAM", "Panduan interpretasi"]
    )

    with tab_prob:
        st.markdown("#### Grafik garis skor prediksi per kelas")
        st.caption(
            "Setiap garis mewakili satu model. Sumbu horizontal menunjukkan kelas ATK, "
            "sedangkan sumbu vertikal menunjukkan skor softmax dalam persen."
        )

        # Visualisasi ini berasal dari skor softmax gambar yang sedang diuji,
        # bukan grafik perubahan akurasi atau loss selama proses training.
        line_chart_data = pd.DataFrame(
            {
                result["model"]: (
                    np.asarray(result["probabilities"], dtype=float) * 100.0
                )
                for result in results
            },
            index=CLASS_NAMES,
        )
        line_chart_data.index.name = "Kelas ATK"
        st.line_chart(line_chart_data, height=340)

        st.markdown("#### Rincian skor untuk setiap kelas")
        st.caption(
            "Skor softmax menunjukkan keluaran relatif model pada gambar yang sedang dianalisis, "
            "bukan akurasi keseluruhan atau probabilitas yang telah dikalibrasi."
        )
        for result in results:
            with st.expander(f"{result['model']} · Prediksi: {result['prediction']}", expanded=True):
                sorted_pairs = sorted(
                    zip(CLASS_NAMES, result["probabilities"]),
                    key=lambda item: item[1],
                    reverse=True,
                )
                for class_name, probability in sorted_pairs:
                    c1, c2 = st.columns([1, 4])
                    with c1:
                        st.markdown(f"**{class_name}**")
                    with c2:
                        st.progress(float(np.clip(probability, 0, 1)))
                    st.caption(f"{float(probability) * 100:.2f}%")

    with tab_cam:
        st.markdown("#### Area citra yang berkontribusi terhadap skor kelas")
        st.caption(
            "Grad-CAM merupakan interpretasi visual kualitatif. Heatmap tidak membuktikan "
            "bahwa model memahami objek atau bahwa prediksinya benar."
        )
        for result in results:
            st.markdown(f"**{result['model']}**")
            st.write(
                f"Prediksi: **{result['prediction']}**  ·  "
                f"Kelas target Grad-CAM: **{result['target_class']}**"
            )
            heatmap = colorize_cam(result["cam"])
            overlay = (
                0.55 * original_array.astype(np.float32) / 255.0
                + 0.45 * heatmap
            ).clip(0, 1)

            cam_cols = st.columns(3, gap="medium")
            with cam_cols[0]:
                st.image(original_array, caption="Citra asli", use_container_width=True)
            with cam_cols[1]:
                st.image(heatmap, caption="Heatmap Grad-CAM", use_container_width=True)
            with cam_cols[2]:
                st.image(overlay, caption="Overlay", use_container_width=True)
            st.divider()

    with tab_notes:
        st.markdown("#### Cara membaca hasil")
        st.markdown(
            """
            - **Prediksi** adalah kelas dengan skor softmax tertinggi dari model.
            - **Confidence** merupakan skor softmax untuk kelas prediksi, bukan jaminan kebenaran.
            - **Probabilitas kelas** memperlihatkan distribusi skor model untuk kelima kategori.
            - **Grad-CAM** menyoroti area fitur yang berkontribusi pada skor kelas target.
            - Untuk memastikan prediksi benar atau salah, gambar harus memiliki label aktual.
            - Hasil pada gambar baru tidak boleh disamakan dengan metrik evaluasi test set penelitian.
            """
        )
        st.warning(
            "Dashboard ini menjalankan inferensi pada gambar yang diunggah. "
            "Dashboard tidak melakukan pelatihan ulang dan tidak menghitung ulang metrik test set."
        )

st.markdown("---")
footer_cols = st.columns([2, 1])
with footer_cols[0]:
    st.caption(
        "ATK Vision · Prototipe klasifikasi citra berbasis EfficientNet-B0, "
        "EfficientNet-B0-CBAM, dan ResNet-18."
    )
with footer_cols[1]:
    st.caption(f"Preprocessing: RGB · Resize {IMAGE_SIZE}×{IMAGE_SIZE} · ImageNet normalization")
