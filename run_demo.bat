@echo off
REM One click for the review: both RAG pipelines + the CrossCheck app.
cd /d "%~dp0"
call run_rags.bat
call run_app.bat
