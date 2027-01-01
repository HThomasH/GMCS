#!/bin/bash
# Train a share of the confirmation at 16 units, four networks at a time, and send each finished one, encrypted.
# Run it again after a stop: finished parts are skipped, others resume. Usage: run.sh SEED...
cd "$(dirname "$0")/.."
export R=${R:-$PWD/runs/confirm16} PY=${PY:-$HOME/venv/bin/python} KEY=${KEY:-$HOME/share.key} OMP_NUM_THREADS=1 PYTHONPATH=$PWD/src
mkdir -p $R/logs $R/start share/done
part() {  # NAME PROFILE SEED OUTPUT LAST [START OPTIONS]
  name=$1 profile=$2 seed=$3 out=$4 last=$5; shift 5; more=
  [ -f $out/generation-$last.pt ] && return 0
  # A stop during the very first save leaves a folder that can neither resume nor start again.
  [ -d $out ] && [ ! -f $out/generation-0.pt ] && mv $out $out.incomplete-$(date +%s)
  [ -f $out/generation-0.pt ] && more=--resume
  $PY -m gmcs.individual configs/$profile.yaml --seed $seed --output $out "$@" $more >> $R/logs/$name.log 2>&1
  code=$?; echo "$(date -u +%FT%TZ) $name exit $code" >> $R/logs/status; return $code
}
send() (  # Encrypt the files of one network that the verdict and the learning curve need, and push them.
  exec 9> $R/send.lock; flock 9; f=share/done/$1.enc
  if [ ! -f $f ]; then
    tar -C $R -cf - start/$1/{config.yaml,manifest.json,generation-600.pt,generation-720.pt} $1/{config.yaml,manifest.json,generation-480.pt,generation-1080.pt,generation-1680.pt} > $R/send.tar || return 1
    openssl enc -aes-256-cbc -pbkdf2 -salt -pass file:$KEY -in $R/send.tar -out $f.part && mv $f.part $f || return 1
  fi
  git add -f $f && { git diff --cached --quiet || git commit -qm "Add the encrypted network $1"; }
  for wait in 0 5 15 45; do
    sleep $((wait + RANDOM % 5))
    # Other machines add their own files to the same branch.
    git pull -q --rebase origin claude/confirm16-share && git push -q origin HEAD:claude/confirm16-share && return 0
  done; return 1
) >> $R/logs/send.log 2>&1
one() {
  part start-$1-$2 campaign16_start_$1 $2 $R/start/$1-$2 720 &&
  part $1-$2 campaign16_$1 $(($2 + 100)) $R/$1-$2 1680 --start $R/start/$1-$2/generation-720.pt &&
  { send $1-$2 || { echo "$(date -u +%FT%TZ) send $1-$2 failed" >> $R/logs/status; false; }; }
}
export -f part one send
prune() {  # Keep one checkpoint in 60 and the latest ones, needed to resume.
  while sleep 60; do for d in $R/*-[0-9]*/ $R/start/*-[0-9]*/; do
    ls $d 2>/dev/null | sed -n 's/^generation-\([0-9]*\)\.pt$/\1/p' | sort -n | head -n -5 |
      awk '$1 % 60' | while read g; do rm -f "${d}generation-$g.pt"; done
  done; done
}
prune & P=$!; trap "kill $P 2>/dev/null" EXIT
for s in "$@"; do echo centralized $s; echo independent $s; done | xargs -P 4 -L 1 bash -c 'one $0 $1'
if [ $? = 0 ]; then echo "$(date -u +%FT%TZ) all done" >> $R/logs/status; else echo "$(date -u +%FT%TZ) ended incomplete" >> $R/logs/status; exit 1; fi
