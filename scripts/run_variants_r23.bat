@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
set TQDM_DISABLE=1
.venv\Scripts\python.exe -u scripts\run_variants.py --variants gated,router --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8 --first-run 2 --runs 2 --workers 5 >> output\experiment\revision\variants_r23.log 2>&1
.venv\Scripts\python.exe -u scripts\run_variants.py --variants flatn --n 100 --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8 --first-run 2 --runs 2 --workers 5 >> output\experiment\revision\variants_r23.log 2>&1
echo VARIANTS_R23_FINISHED >> output\experiment\revision\variants_r23.log
