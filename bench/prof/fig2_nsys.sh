#!/bin/bash
# Figure 1 captures: nsys at iterations 500 / 5000 / 20000 (50 iterations each) for every scene and variant.
# usage: [NSYS=nsys] [PYTHON=python] fig2_nsys.sh <gpu> <scenes,comma> <variants,comma> [gpu key: blackwell|a100|a6000]
GPU=$1; SCENES=$2; VARIANTS=$3; KEY=${4:-blackwell}
# the first GPU key keeps the plain file names; the others get a _<key> suffix and their own entry in out/fig2_data.json
[ "$KEY" = blackwell ] && SUF="" || SUF=_$KEY
cd "$(dirname "$0")"
NSYS=${NSYS:-nsys}; PY=${PYTHON:-python}
mkdir -p nsys out ../logs
for sc in ${SCENES//,/ }; do
  for v in ${VARIANTS//,/ }; do
    tag=fig2_${v}_${sc}${SUF}
    while [ -n "$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
    rm -f nsys/$tag.*.nsys-rep nsys/$tag.*.sqlite
    $NSYS profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=repeat:3 -o nsys/$tag -f true \
      $PY prof_train.py --variant $v --gpu $GPU --scene $sc --capture 500,5000,20000 --capture-len 50 --stats-len 0 \
      --out out/$tag.json > ../logs/$tag.log 2>&1
    for i in 1 2 3; do $NSYS export --type sqlite -o nsys/$tag.$i.sqlite -f true nsys/$tag.$i.nsys-rep > /dev/null 2>&1; done
    echo "[done] $v $sc"
  done
done
$PY fig2_stages.py --scenes $SCENES --variants $VARIANTS --suffix "$SUF" --gpu-key $KEY
