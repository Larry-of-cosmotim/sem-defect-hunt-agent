#!/bin/sh
# usage: rehearse_batch.sh <try-id> <runs>   practice only; stops on a touch alarm or a refused session (HTTP 429)
case "$1" in try-hunt-*) ;; *) echo "practice ids only"; exit 2;; esac
cd "$(dirname "$0")/../.." || exit 2
for i in $(seq 1 "$2"); do
  echo "=== $1 run $i $(date +%H:%M)"
  log=/tmp/rehearse_$1_$i.log; before=$(ls -td runs/*agent-$1 2>/dev/null | head -1)
  HF_HUB_OFFLINE=1 uv run --extra vision python scripts/scored_run.py rehearse "$1" --restart > "$log" 2>&1; echo "rc=$?"
  if grep -Eiq 'HTTP(/[0-9.]+)?[ :]+429([^0-9]|$)|429[ :]+Too Many Requests|status(_code)?[ :=]+429([^0-9]|$)' "$log"; then
    echo "STOP: HTTP 429"; exit 4
  fi
  d=$(ls -td runs/*agent-$1 | head -1)
  if [ "$d" = "$before" ] || ! [ -f "$d/events.jsonl" ]; then tail -5 "$log" | cut -c1-300; echo "STOP: run did not start"; exit 4; fi
  python3 - "$d" <<'E'
import json,sys
print(sys.argv[1])
for l in open(sys.argv[1]+'/events.jsonl'):
    e=json.loads(l);k=e.get('kind')
    if k=='agent_gap_focus': print('  focus best',e['best'])
    if k=='agent_gap_stig': print('  stig',{q:e.get(q) for q in('ok','reason','start','end','residual','trial','pairs')})
    if k=='agent_tool' and e['name'] in('survey','inspect','measure'):
        r=e['result'];print(' ',e['name'],{q:r.get(q) for q in('ok','frames','candidates','id','error','centre_error_px','size_px','mag','value_um','left') if r.get(q) is not None})
    if k=='agent_submit': print('  verdict',e['answer'],e['verdict'])
    if k=='agent_summary': print('  stopped',e['stopped'],e['seconds'])
E
  if grep -Eq '"touchAlarm": ?true' "$d/events.jsonl"; then echo "STOP: touch alarm"; exit 5; fi
done
