@echo off
cd /d "H:\OpenSetRecognition_By_Siddiqui\dashboard"
"C:\Users\CITY3\.conda\envs\yoloVENV\python.exe" "H:\OpenSetRecognition_By_Siddiqui\dashboard\runner.py" --queue_id "9e283007"
rem Exit 0 = queue finished all experiments cleanly.
if errorlevel 1 (
echo.
echo Runner stopped before a clean finish. See queue_logs for this queue.
pause
)
