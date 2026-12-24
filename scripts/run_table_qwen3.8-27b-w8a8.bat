@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
.venv\Scripts\python.exe -u scripts\run_from_evidence.py --labels mantable-n50,kgrows-n50 --models qwen3.8-27b-w8a8 --runs 3 --workers 4 --out output\experiment\revision\table_runs >> output\experiment\revision\table_qwen3.8-27b-w8a8.log 2>&1
echo TABLE_FINISHED >> output\experiment\revision\table_qwen3.8-27b-w8a8.log
