@echo off
set PYTHON=.venv\Scripts\python.exe

if "%1"=="setup" (
    %PYTHON% -m pip install --upgrade pip
    %PYTHON% -m pip install -r requirements.txt
    %PYTHON% -m pip install -e .
    exit /b %ERRORLEVEL%
)

if "%1"=="step1" (
    %PYTHON% scripts\01_validate_rct.py
    exit /b %ERRORLEVEL%
)

if "%1"=="step2" (
    %PYTHON% scripts\02_eda_features.py
    exit /b %ERRORLEVEL%
)

if "%1"=="test" (
    %PYTHON% -m pytest tests\ -v
    exit /b %ERRORLEVEL%
)

if "%1"=="lint" (
    %PYTHON% -m ruff check src\ scripts\ tests\
    exit /b %ERRORLEVEL%
)

if "%1"=="module1" (
    call %0 step1
    if errorlevel 1 exit /b 1
    call %0 step2
    if errorlevel 1 exit /b 1
    call %0 test
    if errorlevel 1 exit /b 1
    call %0 lint
    if errorlevel 1 exit /b 1
    echo Module 1 completed successfully!
    exit /b 0
)

echo Usage: make [setup^|step1^|step2^|test^|lint^|module1]
exit /b 1
