#!/bin/bash
cd /home/ubuntu/repos/hyp_pucker_md
E="env -i PATH=/usr/bin:/bin HOME=/tmp/md_home"
while pgrep -f "run_umbrella.py 2 C36m C36mGP ff99SB" >/dev/null; do sleep 20; done
$E .venv/bin/python src/run_umbrella.py 2 C36m C36mGP --system pro_dipeptide --out md_umbrella_pro --seed 12 > logs/umbrella_pro_a.log 2>&1
for s in pro_dipeptide:3 pro_dipeptide_endo:4; do
  $E .venv/bin/python src/run_md.py ${s%:*} 10 ff99SB ff14SB ff19SB C36m C36mGP --seed ${s#*:} >> logs/md_pro.log 2>&1
done
$E .venv/bin/python src/run_helix.py 10 ff99SB ff14SB ff19SB C36m C36mGP --pull 0.05 --seed 31 > logs/helix_pull.log 2>&1
