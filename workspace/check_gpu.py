#!/usr/bin/env python3
"""Проверка, какая видеокарта реально доступна в контейнере (nvidia-smi / PyTorch / JAX)."""
import os
import shutil
import subprocess


def _run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except Exception as e:
        return 1, "", str(e)


def print_gpu_info():
    print("=" * 72)
    print("ПРОВЕРКА ВИДЕОКАРТЫ (nvidia-smi / CUDA / PyTorch / JAX)")
    print("=" * 72)
    print("NVIDIA_VISIBLE_DEVICES =", os.environ.get("NVIDIA_VISIBLE_DEVICES", "<не задано>"))
    print("CUDA_VISIBLE_DEVICES    =", os.environ.get("CUDA_VISIBLE_DEVICES", "<не задано>"))
    print()

    gpu_names = []
    if shutil.which("nvidia-smi"):
        rc, out, err = _run(["nvidia-smi"])
        if rc == 0:
            print(out)
        else:
            print("nvidia-smi завершился с ошибкой:", err or out)
        rc, out, err = _run([
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        if rc == 0 and out:
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3:
                    name, mem, drv = parts[0], parts[1], parts[2]
                    gpu_names.append(name)
                    print(f"Используется видеокарта: {name} ({mem} MiB), драйвер NVIDIA {drv}")
    else:
        print("nvidia-smi не найден в контейнере.")

    print()
    try:
        import torch
        print("PyTorch:", torch.__version__, "| CUDA в сборке:", torch.version.cuda)
        print("CUDA доступна:", torch.cuda.is_available())
        if torch.cuda.is_available():
            tname = torch.cuda.get_device_name(0)
            if not gpu_names:
                gpu_names.append(tname)
            total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"Используется видеокарта (PyTorch): {tname}, {total:.1f} GiB")
            print(f"GPU для обучения: cuda:0 -> {tname}")
            print("Примечание: используется вывод nvidia-smi / CUDA (это не SLI; технология NVIDIA называется CUDA, утилита — nvidia-smi).")
        else:
            print("ОШИБКА: PyTorch не видит CUDA. GPU не проброшена в контейнер.")
    except Exception as e:
        print("PyTorch-проверка не удалась:", e)

    print()
    try:
        import jax
        print("JAX:", jax.__version__)
        devices = jax.devices()
        print("JAX devices:", [str(d) for d in devices])
        gpu_devs = [d for d in devices if getattr(d, "platform", "") in ("gpu", "cuda")]
        if gpu_devs:
            print("JAX использует GPU:", gpu_devs[0])
        else:
            print("ВНИМАНИЕ: JAX видит только CPU — GPU не инициализирована.")
    except Exception as e:
        print("JAX-проверка не удалась:", e)

    print("=" * 72)
    return gpu_names


if __name__ == "__main__":
    names = print_gpu_info()
    if not names:
        raise SystemExit(1)
