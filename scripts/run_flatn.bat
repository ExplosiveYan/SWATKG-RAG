@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
set TQDM_DISABLE=1
.venv\Scripts\python.exe -u scripts\run_variants.py --variants flatn --n 100 --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8 --runs 1 --workers 3 >> output\experiment\revision\flatn_run.log 2>&1
echo FLATN_FINISHED >> output\experiment\revision\flatn_run.log
