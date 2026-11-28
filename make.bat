@echo off
set PYTHON=.venv\Scripts\python.exe

if "%1"=="" goto help
if "%1"=="setup" goto setup
if "%1"=="step1" goto step1
if "%1"=="step2" goto step2
if "%1"=="step3" goto step3
if "%1"=="step4" goto step4
if "%1"=="step5" goto step5
if "%1"=="step6" goto step6
if "%1"=="step7" goto step7
if "%1"=="step8" goto step8
if "%1"=="step9" goto step9
if "%1"=="step10" goto step10
if "%1"=="test" goto test
if "%1"=="lint" goto lint
if "%1"=="module1" goto module1

:setup
%PYTHON% -m pip install --upgrade pip
%PYTHON% -m pip install -r requirements.txt
%PYTHON% -m pip install -e .
exit /b %ERRORLEVEL%

:step1
%PYTHON% scripts\01_validate_rct.py
exit /b %ERRORLEVEL%

:step2
%PYTHON% scripts\02_eda_features.py
exit /b %ERRORLEVEL%

:step3
echo Step 3 (Baseline Churn Models) stub
exit /b 0

:step4
echo Step 4 (Causal Uplift Meta-Learners) stub
exit /b 0

:step5
echo Step 5 (Uplift Evaluation & Qini/AUUC) stub
exit /b 0

:step6
echo Step 6 (Policy Optimization & Profit Simulation) stub
exit /b 0

:step7
echo Step 7 (Serving & Inference Pipeline) stub
exit /b 0

:step8
echo Step 8 (Monitoring & Drift Detection) stub
exit /b 0

:step9
echo Step 9 (Dashboard & Visualizations) stub
exit /b 0

:step10
echo Step 10 (End-to-End MLOps Orchestration) stub
exit /b 0

:test
%PYTHON% -m pytest tests\ -v
exit /b %ERRORLEVEL%

:lint
%PYTHON% -m ruff check src\ scripts\ tests\
exit /b %ERRORLEVEL%

:module1
call %0 step1
if errorlevel 1 exit /b 1
call %0 test
if errorlevel 1 exit /b 1
call %0 lint
if errorlevel 1 exit /b 1
echo Module 1 completed successfully!
exit /b 0

:help
echo Usage: make [setup^|step1^|step2^|step3^|...^|step10^|test^|lint^|module1]
exit /b 1
