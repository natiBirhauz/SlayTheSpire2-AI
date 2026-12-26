@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title STS2 AI - Medium Load Profile (8 Instances)
echo ==============================================================
echo  Starting Slay the Spire 2 AI Training: MEDIUM BALANCED PRESET
echo  - 8 Parallel Game Instances
echo  - CPU Usage: ~40-45%
echo  - RAM: ~3.5 GB
echo  - Recommended for: Daily computer use, web browsing, YouTube
echo ==============================================================
python run.py all --preset medium
pause
