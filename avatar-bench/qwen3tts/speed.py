import sys, time, torch, soundfile as sf
sys.path.insert(0, "/work")
from qwen_tts import Qwen3TTSModel
from fastqwen import accelerate, accelerate_all
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map="cuda:0", dtype=torch.bfloat16)
REF = "Hola, qué gusto saludarte. Mira, hoy vamos a trabajar algo muy práctico: primero te escucho, luego practicamos juntos, y al final te dejo un reto pequeño para esta semana."
prompt = m.create_voice_clone_prompt(ref_audio="/out/ernesto-ref.wav", ref_text=REF)
(accelerate_all if "all" in sys.argv else accelerate)(m)
S = ["¡Buenas tardes! ¿Cómo te fue con el reto de la semana pasada?",
     "Mira, eso que acabas de decir está muy bien, pero agrégale un detalle personal y devuélvele la pregunta.",
     "Mmm, no estoy seguro del texto exacto de ese artículo; déjame verificarlo."]
for i in range(3):
    t = time.time(); m.generate_voice_clone(text="Hola, ¿cómo estás?", language="Spanish", voice_clone_prompt=prompt); print("warm", i, round(time.time() - t, 1), flush=True)
for i, s in enumerate(S):
    torch.cuda.synchronize(); t = time.time()
    w, sr = m.generate_voice_clone(text=s, language="Spanish", voice_clone_prompt=prompt)
    torch.cuda.synchronize(); dt = time.time() - t; d = len(w[0]) / sr
    sf.write(f"/out/ernesto-fast-es{i+1}.wav", w[0], sr)
    print(f"sent {i+1}: {dt:.2f}s for {d:.2f}s audio -> {dt/d:.2f}", flush=True)
print("peak MB", torch.cuda.max_memory_allocated() // 2**20)
