@echo off
REM Start the CrossCheck Playground. Open http://localhost:8501 once it says "You can now view your Streamlit app".
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python -m streamlit run app/ui.py --server.port 8501 --server.fileWatcherType none
