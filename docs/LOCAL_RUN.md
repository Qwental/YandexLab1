# Практика 2. PandaPickCube — локальный запуск на RTX 4060 Ti (Windows + Docker + Jupyter)

Готовый комплект для запуска обучения PandaPickCube на **локальной видеокарте NVIDIA GeForce RTX 4060 Ti** в Docker на Windows через Jupyter Lab.

Ноутбук сразу проверяет и печатает, какая видеокарта используется:

```text
Используется видеокарта: NVIDIA GeForce RTX 4060 Ti (8188 MiB), драйвер NVIDIA ...
PyTorch ... | CUDA доступна: True
Используется видеокарта (PyTorch): NVIDIA GeForce RTX 4060 Ti, 8.0 GiB
JAX devices: [CudaDevice(id=0)]
```

> Про «SLI»: SLI тут не при чём. Используется **NVIDIA CUDA**; утилита, которая показывает карту, называется **`nvidia-smi`**. В Docker GPU пробрасывается через резервирование NVIDIA-устройства в `docker-compose.yml` (`driver: nvidia`, `capabilities: [gpu]`).

---

## Состав архива

```text
panda_local_rtx4060ti/
├── Dockerfile                            # образ: CUDA 12.8 + PyTorch 2.6 + JAX 0.6.2 + playground 0.1.0
├── docker-compose.yml                    # сервисы panda (Jupyter + GPU) и tensorboard
├── entrypoint.sh                         # старт: nvidia-smi, проверка GPU, Jupyter Lab
├── start.bat                             # запуск в один клик (Windows)
├── stop.bat                              # остановка контейнеров
├── TZ_Practice2_PandaPickCube.md         # ТЗ практики
└── workspace/
    ├── check_gpu.py                      # проверка GPU: nvidia-smi / PyTorch / JAX
    ├── panda_experiments_local.ipynb     # ноутбук с 5 экспериментами и авто-продолжением
    └── runs/                             # сюда сохраняются чекпоинты, логи, отчёты (на хосте)
```

---

## Требования к компьютеру

- Windows 10/11 x64 (рекомендуется Windows 11).
- Видеокарта NVIDIA GeForce RTX 4060 Ti, установлен свежий драйвер NVIDIA (Game Ready или Studio; поддерживающий CUDA 12.8).
- **Docker Desktop for Windows** с backend **WSL 2**.
- Свободно ~20 ГБ на диске под образ (первая сборка скачивает CUDA-образ и Python-пакеты).
- 16 ГБ RAM и больше желательно.

Проверка GPU в Windows (PowerShell):

```powershell
nvidia-smi
```

Должна отобразиться таблица с `NVIDIA GeForce RTX 4060 Ti`.

Проверка проброса GPU в Docker (PowerShell):

```powershell
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

Если эта команда показывает вашу RTX 4060 Ti — всё готово. Если пишет `could not select device driver "nvidia"` — см. раздел «Если GPU не видна в Docker».

---

## Запуск (пошагово)

1. Распакуйте архив, например в `C:\panda_local_rtx4060ti` (желательно путь без кириллицы и пробелов).
2. Откройте PowerShell или проводник в этой папке.
3. Запустите `start.bat` (двойной клик) **или** в PowerShell:

   ```powershell
   cd C:\panda_local_rtx4060ti
   docker compose up -d --build
   ```

   Первая сборка занимает 10–25 минут (скачивается образ `nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04` и ставятся пакеты). Последующие запуски — секунды.

4. Откройте в браузере:

   **http://localhost:8888/lab/tree/panda_experiments_local.ipynb?token=localgpu**

   Пароль/токен: `localgpu` (задан в `docker-compose.yml`).

5. В ноутбуке выполните ячейки сверху вниз:
   - ячейка **«1. Проверка видеокарты»** покажет `nvidia-smi`, строку **`Используется видеокарта: NVIDIA GeForce RTX 4060 Ti ...`**, данные PyTorch и JAX;
   - ячейка **«2. Рабочая папка и окружение»** создаст `/workspace/runs`;
   - ячейка **«3. Функции обучения, инференса и сохранения»** — код экспериментов (не менять);
   - далее 5 запусков: `baseline`, `scale_num_envs_2048`, `box_target_strong`, `qpos_strong`, `own_gripper_box_strong`;
   - ячейка **«9. Сводная таблица, графики и REPORT.md»** соберёт отчёт и графики;
   - ячейка **«10. Доучить эксперимент с чекпоинта»** — продолжить любой запуск с последнего чекпоинта.

6. TensorBoard (логи всех запусков): **http://localhost:6006**

Остановить контейнеры:

```powershell
.\stop.bat
# или
docker compose down
```

Данные и чекпоинты при остановке не теряются — они лежат в `workspace\runs\`.

---

## Что происходит при обучении и где результаты

Для каждого запуска создаётся папка на вашем компьютере:

```text
workspace\runs\<имя_эксперимента>\
├── settings.json       # настройки, гипотеза, веса награды, num_envs, max_iters
├── config.json         # полный конфиг RSL-RL
├── reward_curve.png    # график mean_reward по итерациям
├── reward_curve.json
├── summary.json        # mean_reward, SR (10 эпизодов), время, итог инференса
├── progress.json
└── model_*.pt          # чекпоинты (каждые 25 итераций + финальный)
```

Итоговые файлы в `workspace\`:

- `REPORT.md` — отчёт по пяти запускам;
- `summary.csv` — сводная таблица;
- `comparison.png` — сравнительные графики.

Особенности:
- Чекпоинты сохраняются каждые 25 итераций прямо на диск Windows (через volume `./workspace:/workspace`).
- Если прервать обучение (закрыть вкладку, остановить контейнер, перезапустить компьютер), при следующем запуске ячейка **сама продолжит с последнего чекпоинта** (или пропустит уже завершённый эксперимент).
- Для продолжения любого опыта используйте ячейку 10:

  ```python
  run_experiment(name="baseline", continue_iters=500)
  ```

  Настройки (`num_envs`, `reward_scales`, `seed`) подтянутся из `settings.json` автоматически.

---

## Время обучения

Ориентир на RTX 4060 Ti (может отличаться в 1.5–2 раза в зависимости от CPU/памяти/драйвера):

| Эксперимент | num_envs | 1001 итерация (примерно) |
|---|---:|---:|
| baseline | 4096 | 20–50 мин |
| scale_num_envs_2048 | 2048 | 12–30 мин |
| box_target_strong | 4096 | 20–50 мин |
| qpos_strong | 4096 | 20–50 мин |
| own_gripper_box_strong | 4096 | 20–50 мин |

Если нужно быстро проверить запуск — в ячейке 3 («Функции…») замените `DEFAULT_MAX_ITERS = 1001` на `150` или `300`; чекпоинты сохраняются, потом можно доучить через `continue_iters`. Для получения SR как в методичке (8–10/10 на baseline) нужны полные 1001 итерации или доучивание.

---

## Если GPU не видна в Docker

1. Убедитесь, что `nvidia-smi` работает в обычном PowerShell (без Docker).
2. Обновите драйвер NVIDIA до актуального.
3. Выполните `wsl --update` в PowerShell (от администратора), перезагрузитесь при необходимости.
4. В Docker Desktop: **Settings → General → Use the WSL 2 based engine** (включено), **Settings → Resources → WSL Integration** (включить для вашего дистрибутива).
5. Перезапустите Docker Desktop.
6. Проверьте:

   ```powershell
   docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
   ```

7. Если ошибка осталась — в Docker Desktop откройте **Troubleshoot → Restart Docker Desktop**, затем снова проверьте команду из п. 6.

Признак правильной работы ноутбука: в ячейке 1 появляется строка `Используется видеокарта: NVIDIA GeForce RTX 4060 Ti ...`, а в выводе обучения — `Device -- cuda:0`.

---

## Частые проблемы

| Проблема | Решение |
|---|---|
| Порт 8888 или 6006 занят | Остановите другой процесс или измените порты в `docker-compose.yml` (`"8899:8888"`, `"6007:6006"`) |
| `docker compose` не найден | Обновите Docker Desktop; команда также доступна как `docker-compose` |
| Долгая первая сборка / нехватка места | Освободите ~20 ГБ; образ CUDA большой |
| В ноутбуке `CUDA доступна: False` | См. раздел «Если GPU не видна в Docker»; проверьте, что запуск был через `start.bat` / `docker compose up --build`, а не `docker run` без `--gpus all` |
| Обучение прервалось | Просто заново запустите ячейку эксперимента — продолжит с последнего `model_*.pt` |
| Нужно посмотреть графики | Откройте http://localhost:6006 (TensorBoard) или `workspace\runs\<опыт>\reward_curve.png` |

---

## Для сдачи

После выполнения всех ячеек забрать из `workspace\`:
- `REPORT.md`, `summary.csv`, `comparison.png`;
- `runs\<эксперимент>\reward_curve.png`, `settings.json`, `summary.json`;
- чекпоинты/логи при необходимости (крупные файлы можно оставить на Google Диске/в архиве и дать ссылку).

Требования к отчёту и сдаче — в файле `TZ_Practice2_PandaPickCube.md`.
