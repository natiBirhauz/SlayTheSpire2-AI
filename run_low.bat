@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title STS2 AI - Low Load Profile (4 Instances)
echo ==============================================================
echo  Starting Slay the Spire 2 AI Training: LOW LOAD PRESET
echo  - 4 Parallel Game Instances
echo  - CPU Usage: ~20%
echo  - RAM: ~1.8 GB
echo  - Recommended for: Heavy multitasking, video editing, gaming
echo ==============================================================
python run.py all --preset low
pause
