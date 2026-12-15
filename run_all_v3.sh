#!/bin/bash
ARCH=~/aitex/archive
DATA=~/aitex_v3
RES=v3res
CATS="fabric_00 fabric_01 fabric_02 fabric_03 fabric_04 fabric_05 fabric_06"
S0=$DATA/s0/1shot
mkdir -p $RES/logs

run() {
  local name=$1; shift
  echo "[$(date +%H:%M:%S)] $name"
  "$@" > $RES/logs/$name.log 2>&1 < /dev/null || echo "   !!! ошибка, см. $RES/logs/$name.log"
}
OURS="python3 eval_mvtec.py --cat $CATS"
PC="python3 run_patchcore.py --cat $CATS"
PCA="--coreset 1.0 --tag patchcore_A"
PCB="--coreset 0.1 --tag patchcore_B"
PADIM="--model padim --tag padim"

ours() {
  run ours_$1  $OURS --root $2 --shots $3 --norm --methods plain affine_iso --mean-w 0.1 --save-scores $RES/ours_$1.json
  run light_$1 $OURS --root $2 --shots $3 --norm --methods affine --mean-w 0 --save-scores $RES/light_$1.json
}
pc() {
  run $1_$2 $PC --root $3 $4 --save-scores $RES/$1_$2.json --out $RES/$1_$2_sum.json
}
variants() {
  while read -r name out args; do
    run $name $OURS --root $S0 --shots 1 $args --save-scores $RES/$out.json
  done
}

run light python3 measure_light.py --root $ARCH

run prep_s0   python3 prepare_aitex_v3.py --root $ARCH --out $DATA/s0   --shots 1 4 --seed 0
run prep_ctrl python3 prepare_aitex_v3.py --root $ARCH --out $DATA/ctrl --shots 1   --seed 0 --variant ctrl
for s in 1 2 3 4 5; do
  run prep_s$s python3 prepare_aitex_v3.py --root $ARCH --out $DATA/s$s --shots 1 --seed $s
done

for k in 1 4; do
  ours s0_$k $DATA/s0/${k}shot $k
  pc pcA s0_$k $DATA/s0/${k}shot "$PCA"
  pc pcB s0_$k $DATA/s0/${k}shot "$PCB"
  pc padim s0_$k $DATA/s0/${k}shot "$PADIM"
done

ours ctrl_1 $DATA/ctrl/1shot 1
pc pcA ctrl_1 $DATA/ctrl/1shot "$PCA"
pc pcB ctrl_1 $DATA/ctrl/1shot "$PCB"

variants <<'EOF'
abl_center abl_1_center_only --methods affine --smin 1 --smax 1 --mean-w 0
abl_unb abl_2_fit_unbounded --methods affine --smax 0 --mean-w 0
abl_unbn abl_3_fit_unbounded_norm --methods affine --smax 0 --norm --mean-w 0
abl_bnd abl_4_fit_bounded_nonorm --methods affine --mean-w 0
abl_iso abl_6_iso_no_brightness --norm --methods affine_iso --mean-w 0
sens_B8 sens_light_B8 --norm --methods affine --mean-w 0 --block 8
sens_B32 sens_light_B32 --norm --methods affine --mean-w 0 --block 32
sens_st2 sens_light_stride2 --norm --methods affine --mean-w 0 --stride 2
sens_st8 sens_light_stride8 --norm --methods affine --mean-w 0 --stride 8
sens_bw sens_light_s0.5-2.0 --norm --methods affine --mean-w 0 --smin 0.5 --smax 2.0
sens_bn sens_light_s0.8-1.25 --norm --methods affine --mean-w 0 --smin 0.8 --smax 1.25
sens_w003 sens_full_w0.03 --norm --methods affine_iso --mean-w 0.03
sens_w03 sens_full_w0.3 --norm --methods affine_iso --mean-w 0.3
EOF

for g in 0.7 0.85 1.2 1.4; do
  run gain_light_$g $OURS --root $S0 --shots 1 --norm --methods affine --mean-w 0 --shift gain$g --save-scores $RES/gain_${g}_light.json
  run gain_full_$g  $OURS --root $S0 --shots 1 --norm --methods affine_iso --mean-w 0.1 --shift gain$g --save-scores $RES/gain_${g}_full.json
done

for s in 1 2 3 4 5; do
  ours s${s}_1 $DATA/s$s/1shot 1
  pc pcA s${s}_1 $DATA/s$s/1shot "$PCA"
done

bash make_report_v3.sh $RES/REPORT.txt
