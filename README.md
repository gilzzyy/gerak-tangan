# Hand Tracking Filter — Flying Love & High-FPS Async

Aplikasi filter webcam real-time berbasis gestur tangan menggunakan **Python**, **OpenCV**, **MediaPipe Hand Landmarker**, dan **NumPy** dengan arsitektur *asynchronous* (pelacakan tangan berjalan di thread terpisah agar render tetap high-FPS).

---

## Cara Menjalankan

### 1. Cek Kamera (Opsional — Tahap T0)
```powershell
.\.venv\Scripts\python.exe check_camera.py
```

### 2. Jalankan Aplikasi Utama
```powershell
.\.venv\Scripts\python.exe hand_filter.py
```
Atau jika virtual environment sudah diaktifkan (`.\.venv\Scripts\Activate.ps1`):
```powershell
python hand_filter.py
```
Untuk memilih indeks kamera tertentu (misal kamera ke-2):
```powershell
.\.venv\Scripts\python.exe hand_filter.py 1
```

---

## Panduan Gestur & Filter

| Gestur | Cara Melakukan | Filter Aktif | Warna Skeleton |
| :--- | :--- | :--- | :--- |
| **THUMBS UP** | Kedua tangan jempol ke atas | Tidak ada filter (hanya skeleton) | Hijau neon |
| **RAIN** | Kedua tangan diangkat tinggi di atas bahu/kepala, ≥3 jari menekuk (pose cakar), ibu jari terentang (tahan ±0,25 dtk) | **EXTREME THUNDERSTORM** (tint biru, hujan miring, petir + kilatan, percikan bawah) | Biru muda |
| **LOVE** | Kedua tangan disatukan di depan wajah/dada membentuk hati (ujung telunjuk & ujung ibu jari bertemu) | **FLYING LOVE STREAM** (tint & vignette pink, aliran hati menyembur dari tengah tangan, sparkle, ring) | Pink / ungu |
| **DISCO** | Kedua tangan pose cubit / *finger-heart* (ujung ibu jari & telunjuk menempel) dan terangkat di atas dada | **CYBERPUNK LASER CLUB** (bola disco, sinar laser ujung jari + orb, 24 bar EQ, border berkedip) | Berputar 12 warna/dtk |

Melepas pose atau menurunkan tangan akan mematikan filter dan membersihkan seluruh partikel secara otomatis.

**Musik per-filter:** setiap filter punya lagu yang pas dengan suasananya, otomatis berputar (loop) saat filter aktif, berganti saat filter berubah, dan berhenti saat pose dilepas:

| Filter | Musik |
| :--- | :--- |
| Extreme Thunderstorm | Badai gelap: pad minor, timpani berat, gemuruh petir, desis hujan (76 BPM) |
| Flying Love Stream | Romantis: music box, pad hangat, detak jantung lembut (92 BPM) |
| Cyberpunk Laser Club | EDM klub: kick, clap, bass, arp synth (128 BPM) |

Musik dibuat otomatis oleh kode (`dj_music.py`). Untuk memakai lagu sendiri, taruh file di folder `music/` dengan nama `rain`, `love`, `disco` (atau `dj`) berekstensi `.mp3`/`.wav`/`.m4a`. File musik tidak ikut ter-commit ke GitHub (di-ignore). Tombol `N` untuk mute.

---

## Kontrol Keyboard

| Tombol | Fungsi |
| :---: | :--- |
| `1` / `2` / `3` | *(Opsional, untuk tes manual)* paksa nyalakan Thunderstorm / Flying Love / Laser Club |
| `0` | Kembali ke mode gestur (default saat aplikasi dibuka: filter mati sampai gestur terdeteksi) |
| `N` | Mute / unmute musik DJ |
| `M` | Membalik mode Mirror (ON/OFF) |
| `F` | Masuk / keluar Fullscreen |
| `C` | Berpindah ke kamera berikutnya yang tersedia |
| `D` | Mode Debug Gestur (menampilkan nilai jarak & status jari untuk kalibrasi) |
| `S` | Simpan tangkapan layar (PNG) ke folder `output/` |
| `Q` / `Esc` | Keluar bersih & melepas kamera |

---

## Tips Pencahayaan & Kalibrasi Gestur

- **Pencahayaan:** Pastikan cahaya datang dari depan wajah/tangan (hindari *backlight* jendela di belakang Anda) agar 21 landmark tangan stabil.
- **Jarak kamera:** Posisikan tubuh ±50–80 cm dari webcam sehingga ruang di atas kepala cukup luas untuk gestur **RAIN**.
- **Kalibrasi ambang:** Tekan `D` saat aplikasi berjalan untuk melihat angka `wristY`, `mcpY`, `pinch`, serta jarak `idx`/`thm`. Jika perlu penyesuaian, ubah konstanta ambang di bagian atas `hand_filter.py`:
  - `RAIN_WRIST_Y_MAX`, `RAIN_MCP_Y_MAX`
  - `LOVE_INDEX_DIST_MAX`, `LOVE_THUMB_DIST_MAX`
  - `DISCO_PINCH_DIST_MAX`, `DISCO_WRIST_Y_MAX`

---

## Checklist Uji Penerimaan (UAT)

- [ ] **UAT-01:** Aplikasi terbuka < 5 detik tanpa pesan error.
- [ ] **UAT-02:** Dua tangan masuk frame → skeleton 21 landmark tergambar stabil tanpa tertukar.
- [ ] **UAT-03:** Pose thumbs-up dua tangan → tidak ada filter, skeleton tetap hijau neon.
- [ ] **UAT-04:** Pose RAIN ditahan 3 detik → Thunderstorm menyala ≤ 0,3 dtk, petir berkala, FPS ≥ 60.
- [ ] **UAT-05:** Pose LOVE ditahan 5 detik → hati menyembur dari tengah kedua tangan terus mengalir.
- [ ] **UAT-06:** Pose DISCO ditahan 3 detik → laser mengikuti ujung jari, bola disco & bar EQ beranimasi.
- [ ] **UAT-07:** Lepas semua pose → filter mati dan tidak ada sisa partikel.
- [ ] **UAT-08:** Tombol `M`, `F`, `C`, `Q` (plus `D`, `S`) berfungsi bersih.
- [ ] **UAT-09:** Uji ketahanan 10 menit → tidak crash, FPS & memori stabil.
- [ ] **UAT-10:** Rekam demo ±16 detik dengan alur: `thumbs-up → thunderstorm → flying love → cyberpunk laser club`.
