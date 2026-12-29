DATASET ATK - HASIL FULL PIPELINE
Tanggal proses: 2026-12-27T08:59:58
Folder output: /content/drive/MyDrive/Tugas Kuliah/Semester 7/ML2/Dataset/Dataset_ATK_AllSources_256
Ukuran gambar: RGB 256x256
Target awal: 300 gambar per kelas

Kelas:
- Pensil
- Pulpen
- Tipe-X (Correction Tape + Correction Pen/Fluid)
- Spidol (Highlighter + marker)
- Pemotong (Gunting/Scissor + Cutter)

Pemrosesan:
- ZIP asli hanya dibaca, tidak diubah.
- COCO dan YOLO dipotong berdasarkan bounding box.
- Folder kelas diproses sebagai gambar penuh.
- Standardisasi mempertahankan rasio aspek dan memakai reflect padding.
- Deduplikasi identik dilakukan lintas sumber pada kelas yang sama.
- pHash hanya menandai kemiripan untuk review, tidak menghapus otomatis.
- Indikasi kualitas hanya berupa flag, bukan penghapusan otomatis.
- Split train/validation/test dibuat pada tahap berikutnya dalam notebook ini.

Perhatian:
- Periksa 04_kemiripan_visual.csv dan contact sheet review.
- Periksa 10_potensi_konflik_label_lintas_kelas.csv.
- Verifikasi lisensi pada halaman sumber asli; keberadaan README di ZIP tidak selalu cukup.
- Untuk foto mandiri, lengkapi identitas objek fisik yang sama sebelum split.
- Jangan menganggap 287 gambar per kelas sebagai jaminan akurasi.
