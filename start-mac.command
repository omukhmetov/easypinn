#!/bin/sh
cd "$(dirname "$0")" || exit 1
if ! python3 --version >/dev/null 2>&1; then
  echo "Нужен Python / Python is needed: https://www.python.org/downloads/"
  open https://www.python.org/downloads/ 2>/dev/null
  exit 1
fi
python3 start.py
