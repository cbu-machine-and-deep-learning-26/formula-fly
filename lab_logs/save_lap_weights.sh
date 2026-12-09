#!/bin/bash
# Every 2 minutes, find laps the POLICY drove (not teacher-driven) in a coached run's segments
# and copy the checkpoints just before and after each into runs/first_lap_20261105/<segment>/.
# The "after" checkpoint may not exist yet when a lap is first seen; it is retried until it does.
# Usage: save_lap_weights.sh <loop prefix>       (exits when no job of ours is left)
cd /lab/home/jrussell/formula-fly/runs || exit 1
PREFIX=$1; DEST=${2:-first_lap_20261105}
while squeue -h -u jrussell | grep -q .; do
  for csv in ${PREFIX}_s*/seed_0/episodes.csv; do
    seg_dir=$(dirname "$csv"); seg=$(basename "$(dirname "$seg_dir")" | sed "s/^${PREFIX}_//")
    python3 - "$csv" <<'EOF' | while read -r ep up; do
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    if r.get("lap_complete") == "True" and r.get("teacher_driven") != "True":
        print(r["episode"], r["update"])
EOF
      mkdir -p "$DEST/$seg"
      grep -q "^lap $ep " "$DEST/$seg/saved.txt" 2>/dev/null && continue
      lo=$(printf %05d $(( up / 10 * 10 ))); hi=$(printf %05d $(( up / 10 * 10 + 10 )))
      [ -f "$seg_dir/policy_update_$hi.pt" ] || continue   # wait for the checkpoint after the lap
      for u in $lo $hi; do
        cp -n "$seg_dir/policy_update_$u.pt" "$seg_dir/brain_update_$u.pt" "$DEST/$seg/" 2>/dev/null
      done
      grep -E "^[^,]*,$ep," "$csv" >> "$DEST/$seg/laps.csv"
      echo "lap $ep update $up weights $lo $hi" >> "$DEST/$seg/saved.txt"
      echo "$(date) $seg: saved lap $ep (update $up) with weights $lo and $hi"
    done
  done
  sleep 120
done
echo "$(date) no jobs left; exiting"
