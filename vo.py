"""Gemini TTS voice-over.

  python vo.py voices              # list voices + gender (client.voices.list())
  python vo.py samples             # CTA line in Charon and Algieba -> samples/
  python vo.py generate Charon     # vo/scene1.wav .. vo/scene5.wav with the chosen voice

API key comes from the GEMINI_API_KEY environment variable (never written in code).
"""
import base64, io, os, sys, wave
import numpy as np
from scipy import signal

MODEL = "gemini-3.8-flash-tts"
SR = 24000
STYLE = ("Bahasa Indonesia santai dan natural, tenang, percaya diri, nada rendah, bukan gaya announcer. "
         "Ucapkan 'Midrunners' dalam bahasa Inggris (mid-RAN-ners) dan 'pace' dalam bahasa Inggris (peis).")
SAMPLE_VOICES = ["Charon", "Algieba"]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import VO_TEXT  # single source of truth for the script


_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(http_options={"api_version": "v1beta", "timeout": 90_000})
    return _client


def to_wav24k_mono(data, path):
    """API may return a WAV container or raw PCM16; normalise to 24 kHz mono WAV."""
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data)) as w:
            sr, ch = w.getframerate(), w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
        if ch > 1: x = x.reshape(-1, ch).mean(1)
    else:
        sr, x = SR, np.frombuffer(data, np.int16).astype(float)
    if sr != SR: x = signal.resample_poly(x, SR, sr)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.clip(x, -32768, 32767).astype(np.int16).tobytes())
    print(f"{path}: {len(x) / SR:.2f}s")


def tts(text, path, voice="Charon", style=STYLE):
    r = client().interactions.create(
        model=MODEL,
        input=[{"type": "user_input", "content": [{
            "type": "text",
            "text": text,
            "annotations": [{"type": "speech_metadata", "style": style}],
        }]}],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": voice}]},
    )
    to_wav24k_mono(base64.b64decode(r.output_audio.data), path)


def voices():
    want = [v.lower() for v in SAMPLE_VOICES]
    tok = None
    while True:
        r = client().voices.list(**({"page_token": tok} if tok else {}))
        for v in r.voices: show_voice(v, want)
        tok = r.next_page_token
        if not tok: break


def show_voice(v, want):
        if v.id in want or "-a" in sys.argv:
            print(f"{v.display_name:10} gender={v.gender:7} pitch={v.pitch:7} {v.description}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "samples"
    if cmd == "voices":
        voices()
    elif cmd == "samples":
        for v in SAMPLE_VOICES: tts(VO_TEXT[5], f"samples/{v.lower()}_cta.wav", v)
    elif cmd == "generate":
        v = sys.argv[2]
        only = [int(a) for a in sys.argv[3:]] or list(VO_TEXT)  # e.g. generate Algieba 4 5
        for k in only:
            for attempt in range(3):
                try:
                    tts(VO_TEXT[k], f"vo/scene{k}.wav", v); break
                except Exception as e:
                    print(f"scene{k} attempt {attempt + 1} failed: {str(e)[:150]}")
            else:
                sys.exit(f"scene{k} failed")
