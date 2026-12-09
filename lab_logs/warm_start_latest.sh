#!/bin/bash
# Keep a coached job's warm-start files (BEST/policy_best.pt, brain_best.pt) pointing at the newest
# whole checkpoint of the newest segment, refreshed every minute, so the next segment continues
# from where training is rather than from the best-scoring window. Without coach reviews the next
# segment starts ~2 s after the last ends, so updating only at segment ends would miss it.
# Every new record the loop promotes is copied to best_record/ before anything overwrites it.
# Usage: warm_start_latest.sh <loop prefix> <best dir>      (runs from ~/formula-fly)
cd /lab/home/jrussell/formula-fly
PREFIX=$1; BEST=$2; LOG=runs/$PREFIX/coach_loop.jsonl
records=$(grep -c '"new_best": {' "$LOG" 2>/dev/null || echo 0)
last=""
echo "$(date) watching $LOG; $records records so far"
while squeue -h -u jrussell | grep -q .; do
  now=$(grep -c '"new_best": {' "$LOG" 2>/dev/null || echo 0)
  if [ "$now" -gt "$records" ]; then
    records=$now
    mkdir -p "$BEST/../best_record"
    cp "$BEST"/policy_best.pt "$BEST"/brain_best.pt "$BEST"/best.json "$BEST/../best_record/"
    echo "$(date) new record ($(grep '"new_best": {' "$LOG" | tail -1 | grep -o '"score": [0-9.]*')); copied to best_record/"
  fi
  newest=$(python3 - "$PREFIX" <<'EOF'
import sys, zipfile
from pathlib import Path
prefix = sys.argv[1]
segments = sorted(Path("runs").glob(f"{prefix}_s*/seed_0"), key=lambda d: int(d.parent.name.rsplit("_s", 1)[1]))
for d in reversed(segments):
    ok = []
    for p in d.glob("policy_update_*.pt"):
        b = p.with_name(p.name.replace("policy_", "brain_", 1))
        if b.exists() and zipfile.is_zipfile(p) and zipfile.is_zipfile(b):
            ok.append(int(p.stem.rsplit("_", 1)[1]))
    if ok:
        print(f"{d} {max(ok):05d}")
        break
EOF
)
  if [ -n "$newest" ] && [ "$newest" != "$last" ]; then
    set -- $newest; dir=$1; n=$2
    cp "$dir/policy_update_$n.pt" "$BEST/policy_best.tmp" && cp "$dir/brain_update_$n.pt" "$BEST/brain_best.tmp" \
      && mv "$BEST/policy_best.tmp" "$BEST/policy_best.pt" && mv "$BEST/brain_best.tmp" "$BEST/brain_best.pt" \
      && last="$newest" \
      && echo "{\"warm_start\": \"$dir/policy_update_$n.pt\", \"set_at\": \"$(date -Is)\"}" > "$BEST/warm_start_note.json"
    set -- "$PREFIX" "$BEST"
  fi
  sleep 60
done
echo "$(date) no jobs left; exiting"
