@echo off
chcp 65001 >nul
.venv\Scripts\python.exe -u scripts\run_steps.py --mode both --test-set test_set_small.json
