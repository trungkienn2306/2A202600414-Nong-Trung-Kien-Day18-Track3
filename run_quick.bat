@echo off
chcp 65001 >nul
.venv\Scripts\python.exe -u quick_test.py > quick_test_out.txt 2>&1
