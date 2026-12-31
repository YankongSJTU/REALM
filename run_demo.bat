@echo off
REM REALM one-click demo (Windows): create a virtual environment, install the core dependencies, run the demo.
cd /d %~dp0
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
python demo\run_demo.py --viewer
