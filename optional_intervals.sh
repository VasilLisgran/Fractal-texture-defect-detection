#!/bin/bash
RES=v3res
first=1

compare() {
  [ $first ] || echo
  first=
  echo "######## $1 ########"
  python3 bootstrap_ci.py --by-strip --exclude fabric_05 --a $RES/$2 --a-method $3 --a-shots $6 --b $RES/$4 --b-method $5 --b-shots $6
}

compare "наш полный против простого сравнения (1 эталон)" ours_s0_1.json affine_iso ours_s0_1.json plain 1
compare "наш полный против простого сравнения (4 эталона)" ours_s0_4.json affine_iso ours_s0_4.json plain 4
compare "облегчённый против простого сравнения (1 эталон)" light_s0_1.json affine ours_s0_1.json plain 1
compare "абляция: только центрирование против простого сравнения" abl_1_center_only.json affine ours_s0_1.json plain 1
compare "абляция: облегчённый (границы+нормировка) против «только центрирование»" light_s0_1.json affine abl_1_center_only.json affine 1
compare "абляция: подгонка без границ и нормировки против «только центрирование»" abl_2_fit_unbounded.json affine abl_1_center_only.json affine 1
compare "абляция: подгонка с границами без нормировки против «только центрирование»" abl_4_fit_bounded_nonorm.json affine abl_1_center_only.json affine 1
compare "абляция: полный метод против облегчённого (вклад изометрий и поправки на яркость)" ours_s0_1.json affine_iso light_s0_1.json affine 1
