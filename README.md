# Live Sticker Attack — UAS Computer Vision

YOLO11n, OpenCV, CPU. Target default: bottle, mouse, book (keyboard cadangan).

## Setup Windows 11

Ekstrak ZIP, buka folder `Live_Sticker_Attack` di VS Code. Gunakan terminal PowerShell.
Disarankan Python 3.11 atau 3.12 (64 bit).

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe live.py
```

Bobot yolo11n.pt diunduh otomatis pada run pertama. Internet dibutuhkan untuk instalasi dan unduhan bobot. Jika model sudah tersedia, pengujian menggunakan file lokal. Pilih interpreter `.venv` melalui Python: Select Interpreter.

## Live detection dan capture

Tampilkan satu benda pada satu waktu di depan kamera, dengan pencahayaan merata, latar polos, dan seluruh benda masuk frame. Target harus memiliki confidence minimal 0.50 untuk capture. Ini kriteria kualitas baseline yang berbeda dari threshold keputusan 0.25.

| Tombol | Fungsi |
|---|---|
| 1 / 2 / 3 / 4 | Bottle / Mouse / Book / Keyboard |
| W A S D | Geser patch |
| Z / X | Kurangi / tambah ukuran |
| P | Ganti pola |
| T | Aktif/nonaktif patch |
| Space | Freeze/resume frame |
| C | Simpan frame asli dan screenshot demo (menimpa capture kelas yang sama) |
| Q / Esc | Keluar |

Untuk capture: pilih kelas, tunggu deteksi stabil, tekan Space lalu C, kemudian Space untuk melanjutkan. File asli tidak memiliki patch atau bounding box. Screenshot demo terpisah. Jangan mengubah posisi kamera atau kondisi pencahayaan tanpa alasan di antara capture.

## Kamera lain

```powershell
.\.venv\Scripts\python.exe live.py --scan
.\.venv\Scripts\python.exe live.py --camera 1 --backend msmf --camera-label "Vivo V21 5G"
```

Gunakan indeks sesuai hasil scan. Uji juga `--scan --backend msmf` bila perlu. Untuk Android yang mendukung, aktifkan Link to Windows, lalu Settings > Bluetooth & devices > Mobile devices > Manage devices > Use as connected camera. Periksa terlebih dahulu melalui aplikasi Camera di Windows. Alternatif: software webcam HP yang menyediakan kamera virtual. Kamera USB native belum tentu tersedia pada Vivo V21 5G.

Jika kamera tidak terbuka, tutup aplikasi lain yang memakai kamera, periksa izin Camera untuk desktop apps dan privacy shutter laptop. Coba `--backend msmf` atau `--backend auto`.

## Eksperimen

Keluar dari live.py setelah tiga capture tersimpan. Jalankan:

```powershell
.\.venv\Scripts\python.exe experiment.py --preview
```

Tanpa `--preview` untuk mode terminal saja. Default 3 objek × 3 ukuran × 2 pola × 100 posisi = 1800 pengujian. Apabila menggunakan keyboard sebagai pengganti mouse:

```powershell
.\.venv\Scripts\python.exe experiment.py --objects bottle keyboard book --preview
```

Gunakan `--batch 2` jika RAM terbatas. Bila menurunkan `--imgsz 416` untuk meningkatkan respons live, capture ulang semua objek menggunakan pengaturan tersebut dan gunakan `--imgsz 416` yang sama saat eksperimen. Default 640 direkomendasikan. Kecepatan bergantung pada perangkat. Tekan Q pada preview untuk membatalkan (hasil parsial objek yang selesai tetap di folder hasil). Preview menunjukkan satu posisi terakhir per batch, bukan seluruh stream kamera.

## Hasil

Folder `results/run_.../` dan ZIP `results/run_..._hasil.zip` berisi gambar asli, metadata kamera, screenshot, data 1800 posisi, 18 kondisi, ringkasan objek, heatmap confidence, drop, overlay, paired pattern, top 5, kasus gagal, grafik 300 DPI, verifikasi dan log inferensi. Semua kasus gagal disimpan di CSV dan diverifikasi ulang; contoh gambar hanya posisi minimum dan maksimal tiga kasus gagal paling rendah per kondisi.

Patch berbentuk persegi panjang yang mengikuti rasio aspek bounding box. Ukuran 10/15/20% mengacu luas bounding box yang telah dibulatkan ke piksel. Grid 10×10 menggeser patch dalam bounding box. Kandidat diambil pada confidence >= 0.001, pencocokan IoU >= 0.30. Status memakai kandidat cocok dengan confidence tertinggi dan threshold 0.25. Confidence target adalah confidence tertinggi kelas target yang cocok; 0 jika tidak ada kandidat target. IoU mengacu baseline, bukan ground truth. Heatmap overlay menampilkan pusat patch, bukan atribusi piksel. Setiap patch menggunakan frame asli yang sama. Analisis threshold dilakukan setelah inferensi berdasarkan kandidat tersimpan. Tidak ada klaim generalisasi populasi dari tiga gambar.

`test_pipeline.py` menggunakan model tiruan hanya untuk menguji fungsi, bukan hasil penelitian. Jalankan dengan interpreter venv jika diperlukan. Tidak ada data eksperimen sintetis di ZIP hasil asli.
