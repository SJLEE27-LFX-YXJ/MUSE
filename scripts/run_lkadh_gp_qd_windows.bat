@echo off
cd /d %~dp0\..
python run_muse.py recommend ^
  --config configs\lkadh_flexible.yaml ^
  --training data\LKADH\initial_experiments.csv ^
  --round 1 ^
  --surrogate gp ^
  --acquisition CALIBRATED_QD ^
  --output results\LKADH\gp_calibrated_qd_round1
pause
