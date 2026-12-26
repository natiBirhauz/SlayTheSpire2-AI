@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title STS2 AI - Guardian Supervisor (24/7 Perpetual Self-Healing)
echo ==============================================================
echo  STS2 AI GUARDIAN SUPERVISOR (AUTONOMOUS WATCHDOG)
echo  - 24/7 Crash Recovery & Auto-Resuming from Checkpoint
echo  - Self-Healing Socket & Per-Instance Hang Protection
echo  - Incident Dump Logging in data/crashes/
echo  - Default Preset: MEDIUM (8 Instances)
echo  - Zero-Audio Muted Godot Engine & STS2 FMOD
echo  - Model Research & Optimization Meta-Agent Active
echo ==============================================================
python supervisor.py --preset medium
pause
