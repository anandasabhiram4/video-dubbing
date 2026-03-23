import os
import numpy as np
import soundfile as sf
import librosa

def merge_audio_segments(segments, original_audio, temp_dir):
    print("\n[Stage 5a] Merging audio segments...")
    SR = 22050
    orig, _ = librosa.load(original_audio, sr=SR)
    merged = np.zeros(len(orig), dtype=np.float32)
    for seg in segments:
        start_sample = int(seg["start"] * SR)
        y, _ = librosa.load(seg["dubbed_audio_path"], sr=SR)
        end_sample = min(start_sample + len(y), len(merged))
        merged[start_sample:end_sample] += y[:end_sample - start_sample]
    peak = np.max(np.abs(merged))
    if peak > 0:
        merged = merged / peak * 0.95
    out_path = os.path.join(temp_dir, "dubbed_audio_full.wav")
    sf.write(out_path, merged, SR)
    print(f"  Full dubbed audio → {out_path}")
    return out_path

def merge_video(lipsync_video, dubbed_audio, output_path):
    print("\n[Stage 5b] Merging final video + audio...")
    cmd = f'ffmpeg -y -i "{lipsync_video}" -i "{dubbed_audio}" -c:v copy -c:a aac -b:a 192k -map 0:v:0 -map 1:a:0 "{output_path}" -loglevel error'
    ret = os.system(cmd)
    if ret != 0:
        raise RuntimeError("FFmpeg merge failed.")
    print(f"  ✅ Final dubbed video → {output_path}")
    return output_path
