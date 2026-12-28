#!/bin/bash
cd /home/ubuntu/repos/hyp_pucker_md
E="env -i PATH=/usr/bin:/bin HOME=/tmp/md_home"
while pgrep -f "run_umbrella.py 2 ff14SB ff19SB" >/dev/null; do sleep 20; done
$E .venv/bin/python src/run_umbrella.py 2 ff99SB ff14SB ff19SB --system pro_dipeptide --out md_umbrella_pro --seed 12 > logs/umbrella_pro_b.log 2>&1
$E .venv/bin/python src/run_helix.py 20 ff99SB ff14SB ff19SB C36m C36mGP --seed 21 > logs/helix.log 2>&1
