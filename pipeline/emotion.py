import parselmouth
import librosa
import numpy as np
import os

def extract_emotion_features(audio_path: str, segments: list) -> list:
    print("\n[Stage 1b] Extracting emotion features...")
    y, sr = librosa.load(audio_path, sr=16000)
    snd = parselmouth.Sound(audio_path)
    enriched = []
    for seg in segments:
        start = seg["start"]
        end = seg["end"]
        dur = max(end - start, 0.01)
        pitch = snd.to_pitch()
        pitch_values = pitch.selected_array["frequency"]
        times = pitch.xs()
        mask = (times >= start) & (times <= end) & (pitch_values > 0)
        voiced = pitch_values[mask]
        pitch_mean = float(np.mean(voiced)) if len(voiced) > 0 else 150.0
        pitch_std = float(np.std(voiced)) if len(voiced) > 0 else 20.0
        s_start = int(start * sr)
        s_end = int(end * sr)
        chunk = y[s_start:s_end]
        energy_mean = float(np.mean(librosa.feature.rms(y=chunk))) if len(chunk) > 0 else 0.05
        speech_rate = len(seg["text"].split()) / dur
        enriched.append({**seg, "pitch_mean": pitch_mean, "pitch_std": pitch_std, "energy_mean": energy_mean, "speech_rate": speech_rate, "duration": dur})
        print(f"  Seg {seg['id']:02d} | pitch={pitch_mean:.0f}Hz | energy={energy_mean:.3f}")
    return enriched
