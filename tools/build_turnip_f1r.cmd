@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -host_arch=arm64 -arch=arm64
if errorlevel 1 exit /b 1
"C:\Users\angel\AppData\Local\Programs\Python\Python313-arm64\python.exe" -X utf8 "%~dp0build_turnip_f1r.py" %1
exit /b %errorlevel%
