# Brief Final: Midrunners Motion Video (TikTok)

## Tujuan
Video motion graphic 30 detik untuk TikTok, mengenalkan jasa aktivitas by request (run, walk, ride).
Big idea: **Kamu request, kami gerak.** Aktivitas dikerjakan tim Midrunners, jangan digambarkan sebagai pencapaian fisik pelanggan.
CTA: **DM kami**.

## File pendukung (taruh di folder proyek)
- `render.py`: draf animasi yang sudah jalan (Python, Pillow, OpenCV, NumPy, ffmpeg). Lanjutkan dari sini, jangan mulai dari nol.
- `fonts/`: font Inter versi .otf (Inter dan InterDisplay: SemiBold, Medium, Bold), unduh dari rsms.me/inter
- `reference.mp4`: video referensi gaya (opsional)

## Format
1080x1920, 30 fps, MP4 H.264 + AAC, sekitar 30 detik.

## Gaya
- Kinetic typography minimalis ala Swiss: rata kiri, ruang kosong luas, grid sangat tipis.
- Latar gelap #0A0A0A dan terang #F1F1EF bergantian dengan hard cut.
- Aksen merah #E83D2D, dipakai hemat.
- Teks naik dari balik mask; item yang sudah lewat meredup.
- Logo: wordmark `midrunners.` huruf kecil, Inter SemiBold, pakai titik.
- Tanpa footage manusia, tanpa UI aplikasi palsu, tanpa meniru merek dari video referensi.

## Safe zone
- Konten penting di x 120-960, y 240-1260.
- Mulai y 840 ke bawah, batas kanan jadi x 780.

## Storyboard dan VO
| Scene | Waktu awal | Teks layar | VO | Motion |
|---|---|---|---|---|
| 1 Hook (gelap) | 0-4 | Gimana kalau request-mu bisa gerak? | Ada aktivitas yang pengin jalan, tapi kamu nggak sempat? | Garis merah menggambar sepeda |
| 2 Pilihan (terang) | 4-8 | Run. Walk. Ride. Tinggal pilih. | Lari, jalan, atau gowes? Tinggal pilih. | Kata muncul satu per satu |
| 3 Detail (gelap) | 8-15 | Aktivitas, Jarak, Pace, Lokasi. Suka-suka kamu. | Mau berapa kilo, pace berapa, di daerah mana, bilang aja. | Counter angka, diberi label "contoh" |
| 4 Proses (terang) | 15-22 | Request. Confirm. Gas. | Begitu udah deal, tim kami yang turun ke jalan. | Timeline tiga titik |
| 5 CTA (gelap) | 22-30 | midrunners. Kamu request, kami gerak. DM kami | Midrunners. Kamu yang request, kami yang gerak. DM aja, ya. | Logo masuk dengan bass impact |

Harga belum ditampilkan.

## VO: Gemini TTS (Google AI Studio API)
- Model: `gemini-3.8-flash-tts`
- SDK: `google-genai` 2.25.0 atau lebih baru
- API key dari environment variable `GEMINI_API_KEY`. Jangan ditulis di kode, jangan di-commit (`.env` masuk `.gitignore`).
- Suara: buat sampel kalimat CTA dengan `Charon` dan `Algieba`, biarkan aku pilih. Cek gender suara lewat `client.voices.list()`; aku mau suara pria.
- Satu file WAV per scene (`vo/scene1.wav` sampai `scene5.wav`). Output berupa WAV 24 kHz mono.
- Field `text` dibaca apa adanya, jadi arahan gaya hanya di `speech_metadata.style`.

```python
import base64
from google import genai

client = genai.Client()

def tts(text, path, voice="Charon"):
    r = client.interactions.create(
        model="gemini-3.8-flash-tts",
        input=[{"type": "user_input", "content": [{
            "type": "text",
            "text": text,
            "annotations": [{
                "type": "speech_metadata",
                "style": "Bahasa Indonesia santai dan natural, tenang, percaya diri, nada rendah, bukan gaya announcer",
            }],
        }]}],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": voice}]},
    )
    with open(path, "wb") as f:
        f.write(base64.b64decode(r.output_audio.data))
```

## Audio dan timing
- Ukur durasi tiap file VO, lalu sesuaikan panjang scene: VO mulai 0,3 detik setelah scene masuk, sisakan minimal 0,5 detik setelah selesai.
- Animasi kata mengikuti VO. Total tetap sekitar 30 detik.
- Tanpa musik. SFX (sudah ada di `render.py`) diturunkan saat VO bicara.
- Target loudness akhir sekitar -14 LUFS.

## Urutan kerja
1. Jalankan `python render.py stills` untuk cek draf.
2. Buat sampel suara, tunggu pilihanku.
3. Generate VO, sesuaikan timing, cek beberapa frame dengan overlay safe zone.
4. Render: `python render.py render`
5. Cek durasi, loudness, dan pelafalan "Midrunners" serta "pace".
