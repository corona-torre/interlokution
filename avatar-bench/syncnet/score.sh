#!/usr/bin/env bash
# Usage: score.sh video1.mp4 [video2.mp4 ...]  (videos already framed on the face)
for v in "$@"; do
  n=$(basename "$v" .mp4)
  ffmpeg -loglevel error -y -i "$v" -vf "fps=25,scale=224:224" -ar 16000 -ac 1 /tmp/$n.avi
  r=$(python demo_syncnet.py --videofile /tmp/$n.avi --tmp_dir /tmp/sn_$n 2>&1 | grep -E "AV offset|Min dist|Confidence" | tr '\n' ' ')
  echo "$n: $r"
done
