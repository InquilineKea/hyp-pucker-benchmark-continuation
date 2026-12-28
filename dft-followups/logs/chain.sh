#!/bin/bash
cd /home/ubuntu/repos/hyp_followups
while pgrep -f build_analogs.py >/dev/null; do sleep 10; done
E="env -i PATH=/usr/bin:/bin HOME=/tmp OMP_NUM_THREADS=6"
$E .venv/bin/python src/run_analog_dft.py pro hyp4R hyp4S hyp3a hyp3b > logs/analog_dft.log 2>&1
$E .venv/bin/python src/run_microsolvation.py > logs/microsolvation.log 2>&1
echo CHAIN DONE >> logs/microsolvation.log
