#!/usr/bin/env bash
# Downloads weights once into the models volume, then times Lite generation on one face + one audio.
set -e
M=/models/flashhead
[ -d $M/SoulX-FlashHead-1_3B ] || huggingface-cli download Soul-AILab/SoulX-FlashHead-1_3B --local-dir $M/SoulX-FlashHead-1_3B
[ -d $M/wav2vec2-base-960h ] || huggingface-cli download facebook/wav2vec2-base-960h --local-dir $M/wav2vec2-base-960h
IMG=${BENCH_IMAGE:-/bench/input/face.png}
AUD=${BENCH_AUDIO:-es}
ffmpeg -loglevel error -y -i /bench/input/$AUD.wav -ar 16000 -ac 1 /tmp/es16k.wav
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 /tmp/es16k.wav)
echo "GPU: $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
# Optional: Pro sampling steps (default 20) for speed/quality tests.
if [ -n "$PRO_STEPS" ]; then sed -i "s/sample_steps'] = 20/sample_steps'] = $PRO_STEPS/" flash_head/inference.py; fi
TAG=${BENCH_TAG:-}
for MT in ${BENCH_MODELS:-lite}; do
  OUT=/bench/output/flashhead-$MT$TAG-$AUD.mp4
  ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > /tmp/vram.txt &
  MON=$!
  T0=$(date +%s.%N)
  python generate_video.py --ckpt_dir $M/SoulX-FlashHead-1_3B --wav2vec_dir $M/wav2vec2-base-960h \
    --model_type $MT --cond_image $IMG --audio_path /tmp/es16k.wav --audio_encode_mode stream \
    --save_file $OUT 2>&1 | grep -E "chunk-|Error|error" | tail -40
  T1=$(date +%s.%N); kill $MON
  FR=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $OUT)
  python - <<PY
import json
t=$T1-$T0; fr=$FR; d=$DUR
v=[int(x) for x in open('/tmp/vram.txt').read().split() if x.isdigit()]
print(json.dumps({"name":"flashhead-$MT","frames":fr,"audio_s":round(d,2),"total_s":round(t,1),"fps_incl_load":round(fr/t,1),"realtime_factor_incl_load":round(d/t,2),"vram_peak_mib":max(v) if v else None}))
PY
done
