@echo off
title Qwen4-35B-A3B Turbo (32K)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Qwen4.ps1" %*
if errorlevel 1 pause
