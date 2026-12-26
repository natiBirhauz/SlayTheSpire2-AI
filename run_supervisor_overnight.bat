@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title STS2 AI - Guardian Supervisor OVERNIGHT MAX (14 Instances)
echo ==============================================================
echo  STS2 AI GUARDIAN SUPERVISOR (OVERNIGHT MAX LOAD PRESET)
echo  - 14 Instances Parallel (Max Overnight Throughput)
echo  - 24/7 Crash Recovery & Auto-Resuming from Checkpoint
echo  - Self-Healing Socket & Per-Instance Hang Protection
echo  - Incident Dump Logging in data/crashes/
echo  - Zero-Audio Muted Godot Engine & STS2 FMOD
echo  - Model Research & Optimization Meta-Agent Active
echo ==============================================================
python supervisor.py --preset max
pause
