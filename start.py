"""Installs easypinn next to this file on the first run, then opens its page.

Windows: double-click start-windows.bat. Mac: start-mac.command. Linux: python3 start.py
"""

import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOM = HERE / ".venv"
READY = ROOM / "easypinn-ready.txt"
PYTHON = ROOM / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def version():
    lines = (HERE / "pyproject.toml").read_text(encoding="utf-8").splitlines()
    return next(line for line in lines if line.startswith("version"))


def install():
    print("Первый запуск: устанавливаю программу. Нужен интернет, это займёт несколько минут.")
    print("First run: installing. This needs the internet and takes a few minutes.\n", flush=True)
    venv.create(ROOM, with_pip=True, clear=True)
    pip = [str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check"]
    if platform.system() == "Linux":
        # The usual Linux package brings gigabytes for graphics cards; this one does not.
        subprocess.run([*pip, "torch", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*pip, str(HERE)], check=True)
    READY.write_text(version(), encoding="utf-8")


def main():
    if sys.version_info < (3, 10):
        sys.exit("Нужен Python 3.10 или новее / Python 3.10 or newer is needed: https://www.python.org/downloads/")
    if not READY.exists() or READY.read_text(encoding="utf-8") != version():
        try:
            install()
        except (subprocess.CalledProcessError, OSError) as error:
            sys.exit(f"\nУстановить не удалось. Проверьте интернет и запустите ещё раз.\nInstallation failed: {error}")
    try:
        sys.exit(subprocess.run([str(PYTHON), "-m", "easypinn", *sys.argv[1:]]).returncode)
    except KeyboardInterrupt:
        pass


main()
