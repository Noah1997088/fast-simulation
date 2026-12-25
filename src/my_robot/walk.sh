#!/bin/bash
# 人在车正前方 3m 处左右平滑往复走动
STEP=0.15
TICK=0.05        # 每小步间隔(s)
RANGE=1.2        # 左右摆动幅度(m)
while true; do
  read RX RY _ _ _ YAW <<< "$(gz model -m my_robot -p)"
  FX=$(awk "BEGIN{print $RX+3*cos($YAW)}")
  FY=$(awk "BEGIN{print $RY+3*sin($YAW)}")
  PX=$(awk "BEGIN{print cos($YAW+1.5708)}")
  PY=$(awk "BEGIN{print sin($YAW+1.5708)}")
  # 从 -RANGE 平滑走到 +RANGE
  for s in $(seq -$RANGE $STEP $RANGE); do
    X=$(awk "BEGIN{print $FX+$s*$PX}"); Y=$(awk "BEGIN{print $FY+$s*$PY}")
    gz model -m person1 -x $X -y $Y -z 0
    sleep $TICK
  done
  for s in $(seq $RANGE -$STEP -$RANGE); do
    X=$(awk "BEGIN{print $FX+$s*$PX}"); Y=$(awk "BEGIN{print $FY+$s*$PY}")
    gz model -m person1 -x $X -y $Y -z 0
    sleep $TICK
  done
done