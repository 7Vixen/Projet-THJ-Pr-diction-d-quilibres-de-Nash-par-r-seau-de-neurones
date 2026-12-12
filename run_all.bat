@echo off
REM ===========================================================================
REM  Projet THJ - pipeline complet sous Windows
REM  Usage : run_all.bat [debug|full] [options]
REM    debug            config rapide (configs\debug.yaml, 2 epochs)
REM    full             config complete (configs\default.yaml, defaut)
REM    --force          regenere le cache de jeux (--overwrite)
REM    --epochs N       force le nombre d'epochs d'entrainement
REM    --workers N      processus CPU pour la generation (defaut 4)
REM    --no-tests       saute pytest
REM    --no-install     n'installe rien (echoue si une dependance manque)
REM    --no-pause       ne met pas de pause a la fin (utile en CI)
REM    --help           affiche cette aide
REM ===========================================================================
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "CONFIG=configs\default.yaml"
set "WORKERS=4"
set "GEN_ARGS="
set "TRAIN_EXTRA="
set "NO_TESTS=0"
set "NO_INSTALL=0"
set "NO_PAUSE=0"
set "PREFIX=run_all"

REM ---------------------------------------------------------------------------
REM  Analyse des arguments
REM ---------------------------------------------------------------------------
:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="debug" (
  set "CONFIG=configs\debug.yaml"
  set "WORKERS=1"
  set "PREFIX=debug_run"
  shift
  goto parse_args
)
if /I "%~1"=="full" (
  set "CONFIG=configs\default.yaml"
  set "WORKERS=4"
  set "PREFIX=run_all"
  shift
  goto parse_args
)
if /I "%~1"=="--force" (
  set "GEN_ARGS=--overwrite"
  shift
  goto parse_args
)
if /I "%~1"=="--no-tests" (
  set "NO_TESTS=1"
  shift
  goto parse_args
)
if /I "%~1"=="--no-install" (
  set "NO_INSTALL=1"
  shift
  goto parse_args
)
if /I "%~1"=="--no-pause" (
  set "NO_PAUSE=1"
  shift
  goto parse_args
)
if /I "%~1"=="--workers" (
  set "WORKERS=%~2"
  shift
  shift
  goto parse_args
)
if /I "%~1"=="--epochs" (
  set "TRAIN_EXTRA=--set train.epochs=%~2"
  shift
  shift
  goto parse_args
)
if /I "%~1"=="--help" goto usage
if /I "%~1"=="-h" goto usage
echo Argument inconnu : %~1
goto usage

:usage
echo.
echo Usage: run_all.bat [debug^|full] [options]
echo.
echo   debug            config rapide (configs\debug.yaml, 2 epochs)
echo   full             config complete (configs\default.yaml, defaut)
echo   --force          regenere le cache de jeux
echo   --epochs N       force le nombre d'epochs
echo   --workers N      processus CPU de generation (defaut 4)
echo   --no-tests       saute pytest
echo   --no-install     n'installe aucune dependance
echo   --no-pause       pas de pause finale
echo   --help           cette aide
echo.
goto end_ok

REM ---------------------------------------------------------------------------
REM  Pipeline
REM ---------------------------------------------------------------------------
:args_done
echo ============================================================
echo   Projet THJ - pipeline complet
echo   Config : %CONFIG%
echo ============================================================
echo.

echo [1/7] Detection de Python ...
call :detect_python
if errorlevel 1 goto fail_no_python
%PY% --version
echo.

echo [2/7] Verification des dependances ...
%PY% -c "import torch" >nul 2>nul
if errorlevel 1 (
  if "%NO_INSTALL%"=="1" goto fail_no_torch
  echo   PyTorch absent : installation de la roue CUDA 12.4 ...
  %PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  if errorlevel 1 goto fail_install
)
%PY% -c "import yaml, pandas, matplotlib, nashpy, pytest" >nul 2>nul
if errorlevel 1 (
  if "%NO_INSTALL%"=="1" goto fail_no_deps
  echo   Installation des dependances via requirements.txt ...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 goto fail_install
)
%PY% -c "import torch; print('   PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo.

echo [3/7] Tests unitaires ...
if "%NO_TESTS%"=="1" (
  echo   ignores
) else (
  %PY% -m pytest -q
  if errorlevel 1 goto fail_tests
)
echo.

echo [4/7] Generation du cache de jeux (etiquettes Lemke-Howson) ...
%PY% scripts\generate_data.py --config "%CONFIG%" --workers %WORKERS% %GEN_ARGS%
if errorlevel 1 goto fail_data
echo.

echo [5/7] Entrainement ...
%PY% scripts\train.py --config "%CONFIG%" %TRAIN_EXTRA%
if errorlevel 1 goto fail_train
echo.

echo [6/7] Recherche du dernier checkpoint ...
set "CKPT="
for /f "delims=" %%D in ('dir /b /ad /o-d "checkpoints" 2^>nul') do (
  if not defined CKPT (
    if exist "checkpoints\%%D\best.pt" set "CKPT=checkpoints\%%D\best.pt"
    if not defined CKPT if exist "checkpoints\%%D\last.pt" set "CKPT=checkpoints\%%D\last.pt"
  )
)
if not defined CKPT goto fail_ckpt
echo   Checkpoint : %CKPT%
echo.

echo [7/7] Evaluation - regret, gains, nashpy, baselines, chronometrage ...
%PY% scripts\evaluate.py --config "%CONFIG%" --checkpoint "%CKPT%" --splits val test_seen test_unseen --nashpy --baselines --benchmark --prefix %PREFIX%
if errorlevel 1 goto fail_eval
echo.

echo ============================================================
echo   TERMINE
echo   Checkpoint : %CKPT%
echo   Rapports   : reports\%PREFIX%_*
echo ============================================================
goto end_ok

REM ---------------------------------------------------------------------------
REM  Sous-routines et erreurs
REM ---------------------------------------------------------------------------
:detect_python
set "PY="
where py >nul 2>nul
if errorlevel 1 goto detect_try_python
py -3.11 -c "import sys" >nul 2>nul
if errorlevel 1 goto detect_try_python
set "PY=py -3.11"
exit /b 0
:detect_try_python
python -c "import sys" >nul 2>nul
if errorlevel 1 exit /b 1
set "PY=python"
exit /b 0

:fail_no_python
echo [ERREUR] Python introuvable. Installez Python 3.11 ou 3.12.
goto fail

:fail_no_torch
echo [ERREUR] PyTorch absent. Lancez sans --no-install ou suivez le README.
goto fail

:fail_no_deps
echo [ERREUR] Dependances manquantes. Lancez sans --no-install ou : pip install -r requirements.txt
goto fail

:fail_install
echo [ERREUR] Installation des dependances impossible (reseau / pip).
goto fail

:fail_tests
echo [ERREUR] Tests unitaires en echec - arret du pipeline.
goto fail

:fail_data
echo [ERREUR] Generation du cache de jeux en echec.
goto fail

:fail_train
echo [ERREUR] Entrainement en echec.
goto fail

:fail_ckpt
echo [ERREUR] Aucun checkpoint trouve dans checkpoints\.
goto fail

:fail_eval
echo [ERREUR] Evaluation en echec.
goto fail

:fail
echo.
echo [ECHEC] Le pipeline s'est arrete. Voir le message ci-dessus.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:end_ok
if "%NO_PAUSE%"=="0" pause
exit /b 0
