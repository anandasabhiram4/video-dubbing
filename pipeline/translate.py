import sys
import os
import torch
from huggingface_hub import snapshot_download

INDIC_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "IndicTrans2")
sys.path.insert(0, os.path.abspath(INDIC_PATH))

from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoModelForSeq2SeqLM

LANGUAGE_MAP = {
    "hindi": "hin_Deva", "bengali": "ben_Beng", "telugu": "tel_Telu",
    "marathi": "mar_Deva", "tamil": "tam_Taml", "urdu": "urd_Arab",
    "gujarati": "guj_Gujr", "kannada": "kan_Knda", "odia": "ory_Orya",
    "punjabi": "pan_Guru", "malayalam": "mal_Mlym", "assamese": "asm_Beng",
    "maithili": "mai_Deva", "sanskrit": "san_Deva", "sindhi": "snd_Arab",
}

WHISPER_TO_INDIC = {
    "en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "ta": "tam_Taml",
    "kn": "kan_Knda", "ml": "mal_Mlym", "bn": "ben_Beng", "mr": "mar_Deva",
    "gu": "guj_Gujr", "pa": "pan_Guru", "ur": "urd_Arab", "or": "ory_Orya",
}

def translate(segments: list, source_lang: str, target_lang: str) -> list:
    print(f"\n[Stage 2] Translating to {target_lang}...")
    target_code = LANGUAGE_MAP.get(target_lang.lower())
    if not target_code:
        raise ValueError(f"Unsupported language: {target_lang}")
    src_code = WHISPER_TO_INDIC.get(source_lang[:2], "eng_Latn")
    model_name = "ai4bharat/indictrans2-en-indic-1B" if src_code == "eng_Latn" else "ai4bharat/indictrans2-indic-indic-1B"
    print(f"  Loading model: {model_name}")

    model_dir = snapshot_download(repo_id=model_name)
    sys.path.insert(0, model_dir)
    from tokenization_indictrans import IndicTransTokenizer
    tokenizer = IndicTransTokenizer(
        src_vocab_fp=os.path.join(model_dir, "dict.SRC.json"),
        tgt_vocab_fp=os.path.join(model_dir, "dict.TGT.json"),
        src_spm_fp=os.path.join(model_dir, "model.SRC"),
        tgt_spm_fp=os.path.join(model_dir, "model.TGT"),
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, trust_remote_code=True)
    ip = IndicProcessor(inference=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)
    print(f"  Running on: {device}")

    result = []
    for seg in segments:
        text = seg["text"]
        batch = ip.preprocess_batch([text], src_lang=src_code, tgt_lang=target_code)
        # encode returns a list of ints for a single string
        input_ids = torch.tensor([tokenizer.encode(batch[0])]).to(device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                num_beams=4,
                max_new_tokens=256
            )
        decoded = [tokenizer.decode(outputs[0].cpu().tolist())]
        translated = ip.postprocess_batch(decoded, lang=target_code)
        trans = translated[0]
        result.append({**seg, "translated_text": trans})
        print(f"  [{seg['start']:.1f}s] {text[:40]}...")
        print(f"         → {trans[:40]}...")
    return result
