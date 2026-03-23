import os
import numpy as np
import soundfile as sf
import librosa
import parselmouth
import torch
from TTS.api import TTS

XTTS_LANG = {
    "hindi": "hi", "bengali": "bn", "telugu": "te", "marathi": "mr",
    "tamil": "ta", "urdu": "ur", "gujarati": "gu", "kannada": "kn",
    "odia": "or", "punjabi": "pa", "malayalam": "ml", "assamese": "as",
    "maithili": "hi", "sanskrit": "hi", "sindhi": "ur",
}

def clone_and_synthesize(segments, original_audio, target_lang, temp_dir):
    print(f"\n[Stage 3] Voice cloning → {target_lang}...")
    lang_code = XTTS_LANG.get(target_lang.lower(), "hi")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"  Loading Coqui XTTS v2 on {device}...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    seg_dir = os.path.join(temp_dir, "segments")
    os.makedirs(seg_dir, exist_ok=True)
    result = []
    for seg in segments:
        idx = seg["id"]
        raw_path = os.path.join(seg_dir, f"seg_{idx:03d}_raw.wav")
        final_path = os.path.join(seg_dir, f"seg_{idx:03d}_final.wav")
        tts.tts_to_file(text=seg["translated_text"], speaker_wav=original_audio, language=lang_code, file_path=raw_path)
        _transfer_emotion(raw_path, final_path, seg["pitch_mean"], seg["energy_mean"], seg["duration"])
        result.append({**seg, "dubbed_audio_path": final_path})
        print(f"  Seg {idx:03d} done")
    return result

def _transfer_emotion(src_path, out_path, target_pitch, target_energy, target_duration):
    y, sr = librosa.load(src_path, sr=22050)
    snd = parselmouth.Sound(src_path)
    pitch_obj = snd.to_pitch()
    pv = pitch_obj.selected_array["frequency"]
    current_pitch = float(np.mean(pv[pv > 0])) if np.any(pv > 0) else 150.0
    if current_pitch > 0 and target_pitch > 0:
        semitones = np.clip(12 * np.log2(target_pitch / current_pitch), -6, 6)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
    current_rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    y = y * np.clip(target_energy / current_rms, 0.3, 3.0)
    current_dur = len(y) / sr
    if current_dur > 0 and target_duration > 0:
        y = librosa.effects.time_stretch(y, rate=np.clip(current_dur / target_duration, 0.7, 1.5))
    y = np.clip(y / (np.max(np.abs(y)) + 1e-9), -1.0, 1.0)
    sf.write(out_path, y, sr)
