@echo off
REM ELEC576: launcher used by the scheduled-task test. Runs heartbeat_test.py with the precisionview env.
cd /d "%~dp0"
if not exist logs mkdir logs
"C:\Users\fayl\miniconda3\envs\precisionview\python.exe" -u heartbeat_test.py > logs\heartbeat_test.log 2>&1
