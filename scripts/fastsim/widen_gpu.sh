#!/bin/bash
# If job $1 is still idle, add H200 and V100 to its GPU-name regexp (V100 matches V100S too).
# The schedd puts our submit-file regexp into PreVerRequirements (Requirements -> PreGPURequirements -> ... ->
# PreVerRequirements), so that attribute is edited, not Requirements. usage: widen_gpu.sh JOBID [--dry-run]
J=$1; DRY=$2
S="condor_q -name bigbird15.cern.ch $J"
st=$($S -af JobStatus)
old=$($S -af:r PreVerRequirements)
echo "$(date '+%F %T') job $J status $st"
echo "old: $old"
if [ "$st" != "1" ]; then echo "not idle: nothing changed"; exit 0; fi
case "$old" in *V100*) echo "already allows V100: nothing changed"; exit 0;; esac
cur=$(echo "$old" | grep -oE 'regexp\("[A-Z0-9|]+",GPUs_DeviceName\)' | head -1)
[ -z "$cur" ] && { echo "unexpected expression: nothing changed"; exit 2; }
want=$(echo "$cur" | sed -E 's/"([A-Z0-9|]+)"/"\1|V100"/; s/\|H200\|V100/|H200|V100/')
case "$want" in *H200*) ;; *) want=$(echo "$want" | sed 's/|V100"/|H200|V100"/');; esac
new=${old/"$cur"/"$want"}
echo "new: $new"
[ "$DRY" = "--dry-run" ] && { echo "dry run: nothing changed"; exit 0; }
condor_qedit -name bigbird15.cern.ch "$J" PreVerRequirements "$new"
echo "after: $($S -af:r PreVerRequirements)"
condor_q -name bigbird15.cern.ch "$J" -better-analyze 2>&1 | grep -E "match and are willing|would match if drained"
