@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
.venv\Scripts\python.exe -u scripts\run_from_evidence.py --labels mantable-n50,kgrows-n50 --models deepseek-v4-flash --runs 3 --workers 4 --out output\experiment\revision\table_runs >> output\experiment\revision\table_deepseek-v4-flash.log 2>&1
echo TABLE_FINISHED >> output\experiment\revision\table_deepseek-v4-flash.log
