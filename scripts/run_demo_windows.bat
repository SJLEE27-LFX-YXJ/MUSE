@echo off
cd /d %~dp0\..
python run_muse.py recommend --config configs\demo_quick.yaml --training data\demo\training.csv --round 1 --output results\demo
pause
