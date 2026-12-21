#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  if [[ -x /opt/homebrew/bin/python3.12 ]]; then
    /opt/homebrew/bin/python3.12 -m venv .venv
  else
    python3.12 -m venv .venv
  fi
fi
if [[ ! -e .venv/sightlines-ready ]]; then
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python fetch.py
  touch .venv/sightlines-ready
fi
exec .venv/bin/python src/live.py "$@"
