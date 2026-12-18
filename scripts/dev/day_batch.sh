#!/bin/sh
# full suite, commit if green, then practice runs one after the other
cd "$(dirname "$0")/../.." || exit 2
L=/tmp/day_suite.log
HF_HUB_OFFLINE=1 uv run --extra vision pytest -q -m "slow or not slow" 2>&1 | tail -14 > $L; cat $L
grep -q " passed" $L && ! grep -qE "failed|error" $L || { echo "SUITE FAILED: no commit, no live run"; exit 2; }
git add src tests scripts && git commit -q -m "${1:-Day batch}"; git log --oneline -1
alarm() { d=$(ls -td runs/*/ | head -1); grep -Eq '"touchAlarm": ?true' "$d/events.jsonl" && { echo "STOP: touch alarm in $d"; exit 5; }; return 0; }
PY="uv run --extra vision python"; export HF_HUB_OFFLINE=1
echo "=== probe strong astigmatism $(date +%H:%M)"; $PY scripts/dev/probe_gap_sharp.py --stig 0.35 -0.35 --offsets 0 -6 6 2>&1 | tail -7 | cut -c1-500; alarm
scripts/dev/rehearse_batch.sh try-hunt-gap-particle 2 | cut -c1-420
echo "=== cone $(date +%H:%M)"; uv run --extra vision semhunt agent try-hunt-cone-angle --scripted --restart 2>&1 | tail -12 | cut -c1-600; alarm
scripts/dev/rehearse_batch.sh try-hunt-track-short 1 | cut -c1-700
scripts/dev/rehearse_batch.sh try-hunt-track-crack 1 | cut -c1-700
for i in 1 2; do echo "=== bracket unetched $i $(date +%H:%M)"; $PY scripts/bracket_size.py try-hunt-patch-unetched --restart 2>&1 | tail -4 | cut -c1-330; alarm; done
echo "=== done $(date +%H:%M)"
