#!/bin/bash
# Train one Parnassus network on an interactive lxplus-gpu node (Tesla T4). lxplus kills a user's processes
# (tmux included) at logout, so the caller keeps this ssh session open for the whole run. Checkpoints, metrics and
# the log go to EOS every 30 min; a rerun resumes from the run's last.ckpt on EOS if there is one.
# usage (on the node): run_interactive.sh RUN_NAME CONFIG_NAME [extra finetune args]
RUN=$1; CFG=$2; shift 2
E=/eos/user/s/sqian/sld_parnassus
W=/tmp/sqian_sld_$RUN
OUT=$E/runs/$RUN
echo "host $(hostname)  start $(date)  run $RUN  config $CFG"
source /cvmfs/sft.cern.ch/lcg/views/LCG_110a_cuda/x86_64-el9-gcc13-opt/setup.sh
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $W && cd $W || exit 10
[ -d sld-edm4hep ] || tar xzf $E/code/code_v3.tgz || exit 11
mkdir -p data runs/$RUN/ckpts $OUT/ckpts
for f in sld_mc_v2_train.root sld_mc_v2_test.root; do [ -f data/$f ] || cp $E/data/$f data/ || exit 12; done
md5sum data/*.root
RESUME=()
if [ -f $OUT/ckpts/last.ckpt ]; then cp $OUT/ckpts/last.ckpt runs/$RUN/ckpts/last.ckpt && RESUME=(--resume ../runs/$RUN/ckpts/last.ckpt); echo "resuming from $OUT/ckpts/last.ckpt"; fi
upload() {
  cp -f runs/$RUN/train.log $OUT/train.log 2>/dev/null
  for f in runs/$RUN/*.json runs/$RUN/config.yaml runs/$RUN/log/version_*/metrics.csv runs/$RUN/STOPPED_EARLY; do
    [ -f "$f" ] && cp -f "$f" $OUT/$(basename "$f")
  done
  for f in runs/$RUN/ckpts/*.ckpt; do [ -f "$f" ] && cp -f "$f" $OUT/ckpts/; done
}
( while sleep 1800; do upload; done ) &
up=$!
( cd sld-edm4hep && python -s -m sld_edm4hep.fastsim.finetune --code ../cms-flow-evt \
    -c sld_edm4hep/fastsim/configs/$CFG.yaml --out ../runs/$RUN --data-dir ../data --num-workers 3 \
    "${RESUME[@]}" "$@" ) >> runs/$RUN/train.log 2>&1
rc=$?
kill $up
upload
echo "run $RUN exit $rc  end $(date)"
tr '\r' '\n' < runs/$RUN/train.log | grep -vE 'it/s\]|s/it\]' | tail -15
[ $rc -eq 0 ] && cd /tmp && rm -rf $W
exit $rc
