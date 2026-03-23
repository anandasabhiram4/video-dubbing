import gradio as gr
import os
import tempfile
from pipeline.transcribe import transcribe
from pipeline.emotion import extract_emotion_features
from pipeline.translate import translate
from pipeline.voice_clone import clone_and_synthesize
from pipeline.lipsync import lipsync
from pipeline.merge import merge_audio_segments, merge_video

LANGUAGES = ["hindi","bengali","telugu","marathi","tamil","urdu","gujarati","kannada","odia","punjabi","malayalam","assamese","maithili","sanskrit","sindhi"]

def dub_video(video_path, target_lang):
    if video_path is None:
        return None, "❌ Please upload a video first!"
    # Gradio sometimes passes a dict with 'name' key
    if isinstance(video_path, dict):
        video_path = video_path.get("name") or video_path.get("path")
    if not video_path or not os.path.exists(video_path):
        return None, "❌ Video file not found. Please upload again."
    try:
        temp_dir = tempfile.mkdtemp()
        os.makedirs("output", exist_ok=True)
        output_path = os.path.join("output", f"dubbed_{target_lang}.mp4")
        lipsync_tmp = os.path.join(temp_dir, "lipsync_raw.mp4")
        yield None, "🎙️ Stage 1: Transcribing audio..."
        transcription = transcribe(video_path, temp_dir)
        yield None, "😊 Stage 1b: Extracting emotion features..."
        segments = extract_emotion_features(transcription["audio_path"], transcription["segments"])
        yield None, f"🌐 Stage 2: Translating to {target_lang}..."
        segments = translate(segments, transcription["language"], target_lang)
        yield None, "🎤 Stage 3: Cloning voice + transferring emotion..."
        segments = clone_and_synthesize(segments, transcription["audio_path"], target_lang, temp_dir)
        yield None, "🔊 Stage 5a: Merging audio segments..."
        dubbed_audio = merge_audio_segments(segments, transcription["audio_path"], temp_dir)
        yield None, " Stage 4: Syncing lips..."
        lipsync(video_path, dubbed_audio, temp_dir, lipsync_tmp)
        yield None, "🎬 Stage 5b: Finalizing video..."
        merge_video(lipsync_tmp, dubbed_audio, output_path)
        yield output_path, "✅ Done! Your dubbed video is ready."
    except Exception as e:
        import traceback
        yield None, f"❌ Error: {str(e)}\n{traceback.format_exc()}"

with gr.Blocks(title="Indian Language Video Dubber") as demo:
    gr.Markdown("# 🎬 Indian Language Video Dubber")
    gr.Markdown("Upload a video and select a language to get a dubbed version with the same voice and emotion!")
    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Upload Video")
            lang_dropdown = gr.Dropdown(choices=LANGUAGES, value="hindi", label="Target Language")
            dub_btn = gr.Button("🚀 Start Dubbing", variant="primary")
        with gr.Column():
            video_output = gr.Video(label="Dubbed Video")
            status_text = gr.Textbox(label="Status", value="Waiting...")
    dub_btn.click(fn=dub_video, inputs=[video_input, lang_dropdown], outputs=[video_output, status_text])

if __name__ == "__main__":
    demo.launch()
