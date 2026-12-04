@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
set TQDM_DISABLE=1
.venv\Scripts\python.exe -u scripts\run_from_evidence.py --labels nodense-n50,nosparse-n50,nobonus-n50,noexpansion-n50,full-n50,ordered-n50,full-n10,full-n20,full-n30,full-n80,full-n100,sparseonly-n50,denseonly-n50 --models qwen3.6-35b,deepseek-v4-flash,qwen3.8-27b-w8a8 --runs 1 --workers 5 >> output\experiment\revision\ablations.log 2>&1
echo ABLATIONS_FINISHED >> output\experiment\revision\ablations.log
