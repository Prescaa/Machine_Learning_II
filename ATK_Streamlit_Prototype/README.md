# Prototipe Streamlit Klasifikasi Gambar ATK

Aplikasi ini memuat tiga checkpoint hasil eksperimen:
- EfficientNet-B0
- EfficientNet-B0-CBAM
- ResNet-18

Fitur:
1. Unggah gambar JPG/JPEG/PNG/WEBP.
2. Prediksi satu model atau membandingkan ketiga model.
3. Menampilkan confidence prediksi dan probabilitas lima kelas.
4. Menampilkan Grad-CAM, heatmap, dan overlay.

## Struktur folder

```text
ATK_Streamlit_Prototype/
├── app.py
├── requirements.txt
├── README.md
└── models/
    ├── best_model_EfficientNetB0_Baseline.pth
    ├── best_model_EfficientNetB0_CBAM.pth
    └── best_model_ResNet18.pth
```

## Menjalankan secara lokal

Disarankan menggunakan Python 3.10 atau 3.11 dan virtual environment.

### 1. Buat environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Instal dependensi

```bash
pip install -r requirements.txt
```

Catatan: instalasi `torch` dan `torchvision` harus menggunakan pasangan versi yang kompatibel dengan perangkat. Untuk penggunaan GPU NVIDIA, ikuti perintah instalasi resmi PyTorch yang sesuai dengan versi CUDA pada komputer. Jika tidak, versi CPU dapat digunakan, tetapi inferensi lebih lambat.

### 3. Jalankan aplikasi

```bash
streamlit run app.py
```

Browser biasanya akan membuka aplikasi Streamlit secara otomatis.

## Catatan metodologis

- Arsitektur model dan urutan kelas mengikuti checkpoint penelitian.
- Ukuran input 256×256 dan normalisasi ImageNet mengikuti transformasi evaluasi notebook.
- Grad-CAM menggunakan target layer yang telah ditentukan untuk masing-masing arsitektur:
  - EfficientNet-B0: `backbone.features[-1]`
  - EfficientNet-B0-CBAM: `cbam`
  - ResNet-18: `backbone.layer4[-1]`
- Grad-CAM bersifat kualitatif. Tidak ada nilai "akurasi Grad-CAM" yang dihitung oleh aplikasi ini.
- Confidence score berasal dari softmax. Nilai tersebut bukan jaminan probabilitas kebenaran yang terkalibrasi.
- Prediksi aplikasi pada gambar yang diunggah pengguna bukan hasil evaluasi test set penelitian.

## Catatan distribusi

File checkpoint berukuran besar sehingga repositori aplikasi juga cukup besar. Untuk deployment publik, pertimbangkan penyimpanan checkpoint di layanan file terpisah atau model hosting, dengan pengaturan akses yang sesuai.
