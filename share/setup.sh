#!/bin/bash
# Prepare this machine: Python packages, the four frozen opponents, and a test of the simulator.
set -e
cd "$(dirname "$0")/.."; KEY=${KEY:-$HOME/share.key}; V=${V:-$HOME/venv}
[ -s "$KEY" ] || { echo "The key file $KEY is missing"; exit 1; }
if [ ! -x $V/bin/python ]; then
  if which uv > /dev/null; then uv venv -q --seed --python 3.13 $V; else "$(which python3.13 || which python3)" -m venv $V; fi
  $V/bin/python -m pip install -q torch==2.16.0 numpy==2.5.5 PyYAML==6.0.5
fi
openssl enc -d -aes-256-cbc -pbkdf2 -pass file:$KEY -in share/opponents.enc | tar -xf -
sha256sum -c share/opponents.sha256
lscpu | grep "Model name"; PYTHONPATH=src OMP_NUM_THREADS=1 $V/bin/python share/test.py
