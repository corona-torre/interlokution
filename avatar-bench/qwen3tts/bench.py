"""Qwen3-TTS bench: design one voice per avatar from a text description, then clone it with the
small Base model in Spanish and English and measure per-sentence latency and GPU memory.

Run inside the interlokution-qwen3tts image with /models (HF cache) and /out mounted.
"""
import json
import os
import sys
import time

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

OUT = "/out"
os.makedirs(OUT, exist_ok=True)

# Fictional voices described from each profile (age, origin, role, personality). No real person.
VOICES = {
    "ernesto": dict(lang="Spanish", instruct=(
        "A 42-year-old Mexican man from Monterrey, social skills coach. Warm, energetic, friendly "
        "baritone; expressive and upbeat, smiling while he talks, natural conversational rhythm, "
        "northern Mexican Spanish accent.")),
    "arturo": dict(lang="Spanish", instruct=(
        "A 60-year-old Mexican law professor from Puebla. Deep, calm, mature voice with a slight "
        "rasp; measured, unhurried pace, warm but authoritative, like a seasoned university lecturer. "
        "Central Mexican Spanish accent.")),
    "miguel": dict(lang="Spanish", instruct=(
        "A 38-year-old Mexican man from Guadalajara, airline cabin crew instructor. Clear, confident, "
        "polished mid-range voice; courteous and professional, crisp diction, steady pace, "
        "Mexican Spanish accent.")),
    "claire": dict(lang="English", instruct=(
        "A 40-year-old American woman from Seattle, English teacher. Bright, warm, clear voice; patient "
        "and encouraging, friendly smile in her voice, natural relaxed pace, neutral American accent.")),
}

REF_TEXT = {
    "Spanish": ("Hola, qué gusto saludarte. Mira, hoy vamos a trabajar algo muy práctico: primero te "
                "escucho, luego practicamos juntos, y al final te dejo un reto pequeño para esta semana."),
    "English": ("Hi, it's really nice to see you. So, today we're going to work on something practical: "
                "first I'll listen to you, then we'll practice together, and I'll leave you a small challenge."),
}

TESTS = {
    "es": ("Spanish", [
        "¡Buenas tardes! ¿Cómo te fue con el reto de la semana pasada?",
        "Mira, eso que acabas de decir está muy bien, pero agrégale un detalle personal y devuélvele la pregunta.",
        "Mmm, no estoy seguro del texto exacto de ese artículo; déjame verificarlo.",
    ]),
    "en": ("English", [
        "Good afternoon! How did your week go?",
        "That's a great answer, but try adding one personal detail and then ask a question back.",
    ]),
}


def gpu_mb():
    return round(torch.cuda.max_memory_allocated() / 2**20)


def main(stage):
    report = {}
    if stage in ("design", "all"):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                                          device_map="cuda:0", dtype=torch.bfloat16)
        report["design_load_s"] = round(time.time() - t, 1)
        for name, v in VOICES.items():
            t = time.time()
            wavs, sr = m.generate_voice_design(text=REF_TEXT[v["lang"]], language=v["lang"],
                                               instruct=v["instruct"])
            sf.write(f"{OUT}/{name}-ref.wav", wavs[0], sr)
            report[f"design_{name}_s"] = round(time.time() - t, 1)
            print(name, "designed", report[f"design_{name}_s"], "s", flush=True)
        report["design_peak_mb"] = gpu_mb()
        del m
        torch.cuda.empty_cache()

    if stage in ("clone", "all"):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                                          device_map="cuda:0", dtype=torch.bfloat16)
        report["clone_load_s"] = round(time.time() - t, 1)
        report["clone_weights_mb"] = round(torch.cuda.memory_allocated() / 2**20)
        lat = []
        for name, v in VOICES.items():
            prompt = m.create_voice_clone_prompt(ref_audio=f"{OUT}/{name}-ref.wav",
                                                 ref_text=REF_TEXT[v["lang"]])
            m.generate_voice_clone(text="Hola.", language="Spanish", voice_clone_prompt=prompt)  # warm
            for tag, (lang, sentences) in TESTS.items():
                for i, s in enumerate(sentences):
                    torch.cuda.synchronize()
                    t = time.time()
                    wavs, sr = m.generate_voice_clone(text=s, language=lang, voice_clone_prompt=prompt)
                    torch.cuda.synchronize()
                    dt = time.time() - t
                    dur = len(wavs[0]) / sr
                    lat.append(dict(voice=name, lang=tag, words=len(s.split()), secs=round(dt, 2),
                                    audio=round(dur, 2), rtf=round(dt / dur, 2)))
                    sf.write(f"{OUT}/{name}-qwen-{tag}{i + 1}.wav", wavs[0], sr)
            print(name, "cloned", flush=True)
        report["clone_peak_mb"] = gpu_mb()
        report["latency"] = lat
    json.dump(report, open(f"{OUT}/report-{stage}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "latency"}, ensure_ascii=False))
    if "latency" in report:
        for r in report["latency"]:
            print(r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
