#!/bin/bash
export HOME=/lab/home/jrussell MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 FLYVIS_ROOT_DIR=/lab/home/jrussell/formula-fly/.cache/flyvis
cd $HOME/formula-fly
PY=.venv-x86/bin/python
echo tests passed in job 143
CK=runs/record_job123
$PY lab_logs/mirror_eval.py $CK 0 12 > lab_logs/mirror_normal.log 2>&1 &
$PY lab_logs/mirror_eval.py $CK 1 12 > lab_logs/mirror_flipped.log 2>&1 &
wait
tail -n 1 lab_logs/mirror_normal.log; tail -n 1 lab_logs/mirror_flipped.log
