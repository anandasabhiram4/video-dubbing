import os
import sys
import subprocess

WAV2LIP_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "Wav2Lip")

def lipsync(video_path, dubbed_audio_path, temp_dir, output_path):
    print("\n[Stage 4] Running Wav2Lip lip sync...")
    checkpoint = os.path.join(WAV2LIP_DIR, "checkpoints", "wav2lip_gan.pth")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Wav2Lip weights not found at: {checkpoint}")
    inference_script = os.path.join(WAV2LIP_DIR, "inference.py")
    cmd = [
        sys.executable, inference_script,
        "--checkpoint_path", checkpoint,
        "--face", video_path,
        "--audio", dubbed_audio_path,
        "--outfile", output_path,
        "--resize_factor", "1",
        "--nosmooth",
    ]
    print(f"  Running Wav2Lip...")
    result = subprocess.run(cmd, cwd=WAV2LIP_DIR)
    if result.returncode != 0:
        raise RuntimeError("Wav2Lip inference failed.")
    print(f"  Lip-synced video saved → {output_path}")
    return output_path
