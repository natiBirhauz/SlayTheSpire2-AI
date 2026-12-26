@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title STS2 AI - High Load Profile (11 Instances)
echo ==============================================================
echo  Starting Slay the Spire 2 AI Training: HIGH LOAD PRESET
echo  - 11 Parallel Game Instances
echo  - CPU Usage: ~65-70%
echo  - RAM: ~5.0 GB
echo  - Recommended for: Accelerated training when away from PC
echo ==============================================================
python run.py all --preset high
pause
