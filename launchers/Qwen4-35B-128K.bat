@echo off
title Qwen4-35B-A3B Turbo (128K)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Qwen4.ps1" -ContextSize 131072 -KvType q4_0 %*
if errorlevel 1 pause
