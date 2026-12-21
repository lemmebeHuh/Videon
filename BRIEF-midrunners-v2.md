# Brief: Midrunners Motion Video v2 (TikTok, versi energik)

## Tujuan
Versi kedua video Midrunners yang lebih hidup dan cepat, untuk A/B test dengan video pertama.
Big idea tetap: **Kamu request, kami gerak.** Aktivitas dikerjakan tim Midrunners, jangan digambarkan sebagai pencapaian fisik pelanggan.
CTA: **DM sekarang**. Harga belum ditampilkan.

## File
- `render_v2.py`: renderer v2. Memakai ulang helper dari `render.py` (font, sepeda, generator SFX, mastering).
- `vo.py`: fungsi TTS Gemini yang sama (`gemini-3.8-flash-tts`, API `v1beta`, key dari `GEMINI_API_KEY`).
- `vo_v2/`: satu WAV per baris VO (24 kHz mono).
- `fonts/`: Inter dan InterDisplay (.otf).

## Format
1080x1920, 30 fps, MP4 H.264 + AAC, sekitar 15 sampai 20 detik.

## Gaya (beda dari v1)
- Tetap on-brand: Inter, wordmark `midrunners.`, warna #0A0A0A, #F1F1EF, dan merah #E83D2D.
- Lebih hidup:
  - Merah dipakai sebagai latar penuh di beberapa momen.
  - Cut tiap 0,5 sampai 2 detik, mengikuti kata di VO.
  - Teks pop-in dengan overshoot.
  - Zoom punch dan sedikit guncangan saat hit.
  - Transisi push dengan motion blur.
  - Speed lines, roda sepeda berputar, rute yang tergambar dengan titik bergerak, stopwatch berputar, progress bar.
- Tidak ada momen diam: tiap frame ada yang bergerak.
- Tanpa footage manusia, tanpa UI aplikasi palsu. Angka diberi label "contoh".

## Safe zone
Sama dengan v1: konten penting di x 120-960, y 240-1260. Mulai y 840 ke bawah, batas kanan x 780.

## Storyboard dan VO
VO dibuat per baris, lalu disambung rapat. Jeda antarbaris sekitar 0,05 sampai 0,1 detik, tanpa sisa hening 0,5 detik.

| # | Visual | Teks layar | VO |
|---|---|---|---|
| A1 Hook (merah) | Kata menghantam satu per satu, zoom punch | Nggak / sempat? | Nggak sempat? |
| A2 Hook (gelap) | Hard cut, stopwatch berputar cepat | Lagi / sibuk? | Lagi sibuk? |
| B Janji (terang) | Push transition, sepeda melaju dengan speed lines | Biar kami / yang gerak. | Biar kami yang gerak. |
| C Pilihan | Tiga hard cut: merah, gelap, terang | Run. / Walk. / Ride. | Mau lari, jalan, atau gowes? (versi bahasa Inggris membuat TTS menggantung) |
| D Detail (gelap) | Rute tergambar dengan titik bergerak, counter angka, label "contoh" | Jarak 10 km, Pace 6:30 /km, Lokasi Areamu | Atur jarak, pace, sama lokasinya. |
| E Proses (terang) | Progress bar Request, Confirm, Gas. Kata "Gas." besar | Kamu tinggal request, / Tim kami turun ke jalan. | Kamu tinggal request, tim kami yang turun ke jalan. |
| F CTA (gelap) | Logo slam dengan guncangan, tombol berdenyut | midrunners. Kamu request, kami gerak. DM sekarang | Midrunners. Kamu request, kami gerak. DM sekarang! |

## VO
- Suara: **Algieba** (pria, nada rendah), sama dengan v1.
- Style: Bahasa Indonesia santai, energik, tempo cepat, seperti kreator TikTok. Tetap natural dan bukan gaya announcer.
- Pelafalan: "Midrunners" (mid-RAN-ners) dan "pace" (peis).
- Hening di awal dan akhir tiap file dipotong otomatis sebelum disambung.

## Audio
- Tanpa musik/BGM.
- **SFX lebih keras dari narasi**: stem SFX diset sekitar +2 LU di atas stem VO. Ducking hanya tipis (-2 dB), supaya kata tetap terdengar.
- SFX dibuat natural, bukan sine murni:
  - whoosh di tiap transisi
  - impact di tiap kata hit
  - tick stopwatch dan counter
  - roda sepeda
  - goresan saat rute tergambar
  - langkah lari
  - riser sebelum CTA
  - slam logo
- Ambience jalan yang tipis berjalan di seluruh video, jadi tidak ada hening.
- Target loudness akhir -14 LUFS, true peak di bawah -1 dBTP. Ada pengecekan otomatis bahwa tidak ada hening ≥ 0,3 detik.

## Urutan kerja
1. `python render_v2.py vo`: generate VO per baris.
2. `python render_v2.py stills`: cek frame dengan overlay safe zone.
3. `python render_v2.py preview`: preview 540x960 untuk disetujui.
4. `python render_v2.py render`: render final `midrunners-v2.mp4`.
5. Cek durasi, loudness, hening, dan pelafalan.
6. Thumbnail dan caption menyusul setelah final disetujui.
