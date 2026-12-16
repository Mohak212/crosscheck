@echo off
REM Starts the two demo RAG pipelines (RegBot Pro on :8101, QuickAnswer RAG on :8102).
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set CROSSCHECK_TORCH_THREADS=2
start "RAG A - RegBot Pro" python -m rag_services.server --pipeline A
start "RAG B - QuickAnswer" python -m rag_services.server --pipeline B
