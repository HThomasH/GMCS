#!/bin/bash
# State of this share: processes, last saved generation of each network and its age, errors, disk. It reads no match result.
cd "$(dirname "$0")/../runs/confirm16" || exit 1; date -u +%FT%TZ; echo "training processes: $(pgrep -fc 'python -m gmcs.individual')"; total=0
for d in start/*-[0-9][0-9][0-9][0-9]; do n=${d#start/}; last() { ls $1 2>/dev/null | sed -n 's/^generation-\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1; }
  a=$(last $d); b=$(last $n); g=$((${a:-0} + ${b:-0})); total=$((total + g)); f=$d/generation-$a.pt; [ -n "$b" ] && f=$n/generation-$b.pt
  [ -f $f ] && echo "$n $g/2400, saved $(($(date +%s) - $(stat -c %Y $f))) s ago"
done; echo "total $total"; echo "sent: $(ls ../../share/done/*.enc 2>/dev/null | wc -l)"; tail -n 5 logs/status 2>/dev/null; grep -v "exit 0\|all done" logs/status 2>/dev/null
grep -il "error\|traceback\|rejected\|fatal" logs/*.log 2>/dev/null; df -h . | awk 'NR==2 {print $4 " free"}'
