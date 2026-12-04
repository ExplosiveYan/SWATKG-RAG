@echo off
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
set TQDM_DISABLE=1
.venv\Scripts\python.exe -u scripts\run_revision.py --methods flat,hier --prompt-mode permissive --models deepseek-v4-flash,qwen3.6-35b,qwen3.8-27b-w8a8 --runs 1 --workers 3 >> output\experiment\revision\ablate_prompt.log 2>&1
echo ABLATE_PROMPT_FINISHED >> output\experiment\revision\ablate_prompt.log
