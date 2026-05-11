@echo off
setlocal

REM Przejdź do folderu, w którym leży ten plik .cmd
cd /d "%~dp0"

REM Sprawdź czy venv istnieje
if not exist ".venv\Scripts\activate.bat" (
  echo [ERROR] Nie znaleziono .venv\Scripts\activate.bat
  echo Upewnij sie, ze .venv jest utworzony w katalogu repo (python -m venv .venv).
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"

REM Uruchom skrypt
python "smoke_test_local_diffusers.py"

echo.
echo --- Gotowe ---
pause
