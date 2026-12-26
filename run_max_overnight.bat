@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title STS2 AI - Overnight Max Load Profile (14 Instances)
echo ==============================================================
echo  Starting Slay the Spire 2 AI Training: MAX OVERNIGHT PRESET
echo  - 14 Parallel Game Instances
echo  - CPU Usage: ~85-90%
echo  - RAM: ~6.5 GB
echo  - Recommended for: Overnight training while sleeping
echo ==============================================================
python run.py all --preset max
pause
