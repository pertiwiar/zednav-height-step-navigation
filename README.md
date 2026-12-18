<div align="center">

# zednav

**Estimasi tinggi badan otomatis, panjang langkah dinamis, dan navigasi ke benda tujuan, semuanya dari satu kamera ZED 2.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![ZED SDK](https://img.shields.io/badge/ZED%20SDK-5.4.1-0078D4?style=flat-square)
![Jetson](https://img.shields.io/badge/Jetson%20Orin%20Nano-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Body](https://img.shields.io/badge/Body%20Tracking-BODY__38-orange?style=flat-square)

</div>

---

## Fitur

| Modul | Fungsi |
|---|---|
| **Tinggi badan otomatis** | Memperkirakan tinggi tanpa input manual. Tiga estimator per frame (tinggi mata, tinggi bahu, panjang tungkai) memakai rasio antropometri. Hanya diperbarui saat tubuh utuh, tegak, dan tidak terpotong frame. |
| **Panjang langkah dinamis** | Awalnya dari prior `L = k·H`, lalu disesuaikan dengan separasi langkah yang terukur dari gerak kaki, sehingga personal untuk tiap orang. |
| **Hitung langkah** | Mendeteksi langkah dari keypoint kaki, lalu menghitung jarak tempuh. |
| **Navigasi ke target** | Klik titik di video lalu dapat posisi 3D target dari point cloud. Sistem menampilkan jarak horizontal dan *bearing* (kiri/kanan arah jalan). |
| **Visualisasi real-time** | Overlay kerangka tubuh, tinggi, langkah, dan arah ke target. |

## Struktur

```
zed_navigation_main.py     # program utama (adapter PyZED + loop tampilan)
zednav/
├── body38.py              # indeks keypoint BODY_38
├── filters.py             # filter robust (window, One-Euro)
├── height_estimation.py   # modul 1: tinggi otomatis
├── step_length.py         # modul 2: panjang langkah dinamis
├── step_counting.py       # modul 3: hitung langkah
├── navigation.py          # modul 4: navigasi & konteks ruangan
├── pipeline.py            # orkestrasi per-frame (murni Python/NumPy)
└── visualization.py       # overlay & skeleton
tests/test_synthetic.py    # uji logika dengan data sintetis
```

## Cara Pakai

**Kebutuhan:** ZED 2, ZED SDK 5.4.1 + PyZED, Python 3, OpenCV, NumPy.

```bash
python3 zed_navigation_main.py --model medium --log run.csv
```

**Kontrol:**

| Tombol | Aksi |
|---|---|
| Klik video | Set target tujuan |
| `c` | Hapus target |
| `r` | Reset hitungan langkah dan lintasan |
| `n` | Mulai ruangan/epoch baru |
| `q` / `ESC` | Keluar |

Opsi `--log` menyimpan data tiap frame ke CSV (tinggi, panjang langkah, jumlah langkah, jarak, bearing, status navigasi).

## Pengujian

```bash
python3 -m pytest tests/
```

> Uji di `tests/` memakai **data sintetis** untuk memeriksa logika. Itu bukan hasil akurasi dari pengukuran nyata.

## Catatan

- Konstanta awal (misalnya `k0 = 0.415` untuk prior panjang langkah) adalah pendekatan umum dan perlu divalidasi pada pengguna.
- Koordinat navigasi memakai frame WORLD dari ZED (Y-up, meter), belum dikalibrasi ke peta ruangan tertentu.

## Penulis

Dibuat oleh **Pertiwi Susliani Arnoldus** ([@pertiwiar](https://github.com/pertiwiar)).

## Lisensi

MIT. Lihat berkas [LICENSE](LICENSE).
