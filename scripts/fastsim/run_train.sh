#!/bin/bash
# lxbatch GPU job: train one Parnassus network (particle or event) on the SLD ntuples ($DATA, code tarball $CODE).
# Inputs come from EOS; checkpoints, metrics and logs go back to EOS every 30 min and at the end.
# Only summary.txt is transferred back by condor (keep the sandbox output small).
# usage: run_train.sh RUN_NAME CONFIG_NAME [extra finetune args, e.g. --init ../cms-flow-evt/...ckpt]
RUN=$1; CFG=$2; shift 2
E=root://eosuser.cern.ch//eos/user/s/sqian/sld_parnassus
CODE=${CODE:-code_v4.tgz}
DATA=${DATA:-sld_mc_v3}
OUT=$E/runs/$RUN
echo "host $(hostname)  start $(date)  run $RUN  config $CFG" | tee summary.txt
source /cvmfs/sft.cern.ch/lcg/views/LCG_110a_cuda/x86_64-el9-gcc13-opt/setup.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a summary.txt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
xrdcp -s $E/code/$CODE . && tar xzf $CODE || exit 11
mkdir -p data && xrdcp -s $E/data/${DATA}_train.root data/ && xrdcp -s $E/data/${DATA}_test.root data/ || exit 12
md5sum data/*.root | tee -a summary.txt
upload() {
  xrdcp -f -s runs/$RUN/train.log $OUT/train.log
  for f in runs/$RUN/*.json runs/$RUN/config.yaml runs/$RUN/log/version_0/metrics.csv runs/$RUN/STOPPED_EARLY; do
    [ -f "$f" ] && xrdcp -f -s "$f" $OUT/$(basename "$f")
  done
  for f in runs/$RUN/ckpts/*.ckpt; do [ -f "$f" ] && xrdcp -f -s "$f" "$OUT/ckpts/$(basename "$f")"; done
}
mkdir -p runs/$RUN
( while sleep 1800; do upload; done ) &
up=$!
( cd sld-edm4hep && python -s -m sld_edm4hep.fastsim.finetune --code ../cms-flow-evt \
    -c sld_edm4hep/fastsim/configs/$CFG.yaml --out ../runs/$RUN --data-dir ../data --num-workers 3 "$@" ) \
    > runs/$RUN/train.log 2>&1
rc=$?
kill $up
upload
{ echo "run $RUN exit $rc  end $(date)"; cat runs/$RUN/timing.json 2>/dev/null; cat runs/$RUN/STOPPED_EARLY 2>/dev/null;
  tr '\r' '\n' < runs/$RUN/train.log | grep -vE 'it/s\]|s/it\]' | tail -40; } >> summary.txt
rm -rf data runs $CODE cms-flow-evt sld-edm4hep
exit $rc
