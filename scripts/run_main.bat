@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
set TQDM_DISABLE=1
if not exist output\experiment\revision mkdir output\experiment\revision
for %%r in (1 2 3) do (
  .venv\Scripts\python.exe scripts\run_revision.py --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8 --first-run %%r --runs 1 --workers 6 >> output\experiment\revision\main_run.log 2>&1
)
echo MAIN_RUNS_FINISHED >> output\experiment\revision\main_run.log
