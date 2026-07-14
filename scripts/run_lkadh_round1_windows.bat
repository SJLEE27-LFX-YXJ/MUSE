@echo off
cd /d %~dp0\..
python run_muse.py recommend --config configs\lkadh_muse.yaml --training data\LKADH\initial_experiments.csv --round 1 --output results\LKADH\round1
pause
