import time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", device_map="cuda:0", dtype=torch.bfloat16)
REF = "Hola, qué gusto saludarte. Mira, hoy vamos a trabajar algo muy práctico: primero te escucho, luego practicamos juntos, y al final te dejo un reto pequeño para esta semana."
prompt = m.create_voice_clone_prompt(ref_audio="/out/ernesto-ref.wav", ref_text=REF)
talker = m.model.talker
cp = talker.code_predictor
print("talker layers", talker.config.num_hidden_layers, "hidden", talker.config.hidden_size,
      "| cp layers", cp.config.num_hidden_layers, "hidden", cp.config.hidden_size, "groups", talker.config.num_code_groups)
stats = {"cp": 0.0, "n": 0}
orig = cp.generate
def timed(*a, **k):
    torch.cuda.synchronize(); t = time.time(); r = orig(*a, **k); torch.cuda.synchronize()
    stats["cp"] += time.time() - t; stats["n"] += 1; return r
cp.generate = timed
s = "Mira, eso que acabas de decir está muy bien, pero agrégale un detalle personal y devuélvele la pregunta."
m.generate_voice_clone(text="Hola.", language="Spanish", voice_clone_prompt=prompt)
stats.update(cp=0.0, n=0)
torch.cuda.synchronize(); t = time.time()
w, sr = m.generate_voice_clone(text=s, language="Spanish", voice_clone_prompt=prompt)
torch.cuda.synchronize(); tot = time.time() - t
print(f"total {tot:.2f}s audio {len(w[0])/sr:.2f}s | code predictor {stats['cp']:.2f}s over {stats['n']} steps ({1000*stats['cp']/max(stats['n'],1):.1f} ms/step)")
