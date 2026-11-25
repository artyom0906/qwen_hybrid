#!/usr/bin/env bash
# The ralph loop without the plugin: N fresh-context iterations of kernels/program.md in this tree.
#   ./loop.sh <model id> <iterations>
set -u
cd "$(dirname "$0")/.."
MODEL=$1; N=$2; L=kernels/loop_logs; S=$(date -u +%Y%m%d-%H%M%S)
for i in $(seq 1 "$N"); do
  echo "=== $S iteration $i $(date -u +%H:%M:%S)" | tee -a $L/loop.log
  claude -p "Do exactly one iteration of kernels/program.md. Work only inside the current directory." \
    --model "$MODEL" --effort high --permission-mode acceptEdits \
    --allowedTools Bash Read Edit Write Grep Glob --output-format json > "$L/${S}_iter_$i.json" 2>> $L/loop.log
  echo "rc=$? $(python3 -c "import json;d=json.load(open('$L/${S}_iter_$i.json'));print('cost',round(d.get('total_cost_usd',0),2))" 2>&1)" | tee -a $L/loop.log
  cp kernels/progress.md "$L/${S}_progress_after_$i.md"
  python3 -c "import json,sys;r=json.load(open('$L/${S}_iter_$i.json')).get('result','').strip().splitlines();sys.exit(0 if r and r[-1].strip()=='<promise>CONVERGED</promise>' else 1)" && break
done
echo "=== done $(date -u +%H:%M:%S)" | tee -a $L/loop.log
