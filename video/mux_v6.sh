#!/bin/bash
cd "$(dirname "$0")"
for try in 1 2 3 4 5; do
  while [ "$(free -m | awk '/Mem:/{print $7}')" -lt 3500 ]; do sleep 15; done
  echo "$(date +%H:%M:%S) mux try $try"
  ffmpeg -y -v error -i video_only.mp4 -i mix_final.wav -vf "ass=captions_v6.ass:fontsdir=/usr/share/fonts" -t 360.323 -c:v libx264 -preset medium -threads 3 -crf 16 -r 60 -pix_fmt yuv420p -c:a aac -b:a 192k -ar 48000 csai_walkthrough_v6raw.mp4 2>>mux_v6.log
  if ffprobe -v error -show_entries format=duration -of csv=p=0 csai_walkthrough_v6raw.mp4 2>/dev/null | grep -q '^360\.3'; then
    ffmpeg -v error -y -i csai_walkthrough_v6raw.mp4 -c copy -bsf:v h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1 -movflags +faststart csai_walkthrough_final_v6.mp4
    cd "${VIDEO_KIT:-/workspace/video-kit}" && python3 vk.py qa "$OLDPWD"/csai_walkthrough_final_v6.mp4 > "$OLDPWD"/qa_v6.txt 2>&1
    echo "$(date +%H:%M:%S) MUXOK"; exit 0
  fi
  sleep 20
done
echo MUXGAVEUP
