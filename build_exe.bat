@echo off
setlocal

set PYTHON_EXE=.venv\Scripts\python.exe
if not exist "%PYTHON_EXE%" (
  echo [ERROR] Python virtual environment not found at %PYTHON_EXE%
  echo Create it with: python -m venv .venv
  exit /b 1
)

echo [1/3] Installing PyInstaller...
"%PYTHON_EXE%" -m pip install --upgrade pyinstaller
if errorlevel 1 exit /b 1

echo [2/3] Building executable bundle...
"%PYTHON_EXE%" -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --name memory_prisms_ai_cooker ^
  --onedir ^
  --add-data "templates;templates" ^
  --add-data "static;static" ^
  app.py
if errorlevel 1 exit /b 1

echo [3/3] Build complete.
echo Run: dist\memory_prisms_ai_cooker\memory_prisms_ai_cooker.exe

endlocal
