"""Installs easypinn on the first run, then opens its page.

Windows: double-click start-windows.bat. Mac: start-mac.command. Linux: python3 start.py

With an NVIDIA graphics card, once: start-windows-nvidia.bat, or python3 start.py --gpu
To see how much faster it is: python start.py --compare
"""

import hashlib
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOM = HERE / ".venv"
if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
    # Not next to this file: OneDrive would upload gigabytes, and long paths may fail.
    ROOM = Path(os.environ["LOCALAPPDATA"]) / "easypinn" / hashlib.sha256(str(HERE).lower().encode()).hexdigest()[:8]
READY = ROOM / "easypinn-ready.txt"
GPU = " for graphics cards"
PYTHON = ROOM / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def version():
    lines = (HERE / "pyproject.toml").read_text(encoding="utf-8").splitlines()
    return next(line for line in lines if line.startswith("version"))


def card_packages():
    """Where pip finds the PyTorch that fits the graphics card and its driver."""
    command = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    try:
        name, driver = subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()[0].rsplit(", ", 1)
        recent = int(driver.split(".")[0]) >= 580
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        sys.exit("Видеокарта NVIDIA или её драйвер не найдены / No NVIDIA graphics card or driver was found: https://www.nvidia.com/drivers")
    print(f"{name}, driver {driver}")
    # PyTorch for CUDA 13 needs driver 580 and Python 3.11; the one for CUDA 12.6 also works with older ones.
    return "cu132" if recent and sys.version_info >= (3, 11) else "cu126"


def install(gpu):
    source = card_packages() if gpu else "cpu" if platform.system() == "Linux" else None
    print("Первый запуск: устанавливаю программу. Нужен интернет, это займёт несколько минут.")
    print("First run: installing. This needs the internet and takes a few minutes.\n", flush=True)
    ROOM.parent.mkdir(parents=True, exist_ok=True)
    venv.create(ROOM, with_pip=True, clear=True)
    pip = [str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check"]
    if gpu:
        print("Версия для видеокарты: несколько гигабайт. / The version for graphics cards: several gigabytes.\n", flush=True)
    if source:
        # The usual package brings gigabytes for graphics cards on Linux and nothing for them on Windows.
        subprocess.run([*pip, "torch", "--index-url", f"https://download.pytorch.org/whl/{source}"], check=True)
    subprocess.run([*pip, str(HERE)], check=True)
    READY.write_text(version() + GPU * gpu, encoding="utf-8")


def main():
    if sys.version_info < (3, 10):
        sys.exit("Нужен Python 3.10 или новее / Python 3.10 or newer is needed: https://www.python.org/downloads/")
    arguments = sys.argv[1:]
    ready = READY.read_text(encoding="utf-8") if READY.exists() else ""
    gpu = "--gpu" in arguments or ready.endswith(GPU)  # a new version keeps the choice
    if gpu and platform.system() == "Darwin":
        sys.exit("На Mac видеокарты NVIDIA нет / There is no NVIDIA graphics card in a Mac")
    if ready != version() + GPU * gpu:
        try:
            install(gpu)
        except (subprocess.CalledProcessError, OSError) as error:
            sys.exit(f"\nУстановить не удалось. Проверьте интернет и запустите ещё раз.\nInstallation failed: {error}")
    module = "easypinn.compare" if "--compare" in arguments else "easypinn"
    arguments = [part for part in arguments if part not in ("--gpu", "--compare")]
    try:
        sys.exit(subprocess.run([str(PYTHON), "-m", module, *arguments]).returncode)
    except KeyboardInterrupt:
        pass


main()
