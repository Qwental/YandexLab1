@echo off
chcp 65001 >nul
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo [ОШИБКА] Docker не найден. Установи Docker Desktop и включи WSL2 backend.
  pause
  exit /b 1
)

echo ============================================================
echo  Сборка и запуск PandaPickCube (RTX 4060 Ti, Docker GPU)
echo  Первая сборка образа занимает 10-25 минут, потом быстро.
echo ============================================================
docker compose up -d --build
if errorlevel 1 (
  echo [ОШИБКА] Не удалось запустить контейнер. Смотри вывод выше и README.md.
  pause
  exit /b 1
)

echo Ожидание старта Jupyter...
timeout /t 8 /nobreak >nul

echo.
echo Jupyter:    http://localhost:8888/lab/tree/panda_experiments_local.ipynb?token=localgpu
echo TensorBoard: http://localhost:6006
echo.
start "" "http://localhost:8888/lab/tree/panda_experiments_local.ipynb?token=localgpu"
pause
