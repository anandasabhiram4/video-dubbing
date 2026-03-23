import whisper
import os

def transcribe(video_path: str, temp_dir: str) -> dict:
    print("\n[Stage 1] Transcribing with Whisper...")
    audio_path = os.path.join(temp_dir, "original_audio.wav")
    os.system(f'ffmpeg -y -i "{video_path}" -vn -acodec pcm_s16le -ar 16000 -ac 1 "{audio_path}" -loglevel error')
    print(f"  Audio extracted → {audio_path}")
    model = whisper.load_model("medium")
    result = model.transcribe(audio_path, word_timestamps=True, verbose=False)
    segments = []
    for seg in result["segments"]:
        segments.append({"id": seg["id"], "start": seg["start"], "end": seg["end"], "text": seg["text"].strip()})
    print(f"  Detected language: {result['language']}")
    print(f"  Segments found: {len(segments)}")
    return {"audio_path": audio_path, "language": result["language"], "segments": segments, "full_text": result["text"].strip()}
