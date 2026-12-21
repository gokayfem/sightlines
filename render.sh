#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p cache dist
.venv/bin/python src/live.py --benchmark --record
.venv/bin/python src/export.py
.venv/bin/python src/sound.py
ffmpeg -v error -nostdin -y -i cache/score.wav -af loudnorm=I=-15:TP=-1.5:LRA=9 -ar 48000 -b:a 256k cache/sound.m4a
ffmpeg -v error -nostdin -y -i cache/graded.mp4 -i cache/sound.m4a -map 0:v -map 1:a -c copy -movflags faststart -metadata title="Sightlines — 100 people" -metadata comment="Estimated gaze directions. Footage by Kuiyibo Campos on Pexels, 40772168." dist/Sightlines-4K.mp4
ffmpeg -v error -nostdin -y -i dist/Sightlines-4K.mp4 -vf scale=1920:1080:flags=lanczos -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p -g 50 -movflags faststart -c:a copy dist/Sightlines.mp4
echo "Finished 4K and 1080p films in dist."
