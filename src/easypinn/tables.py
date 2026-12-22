"""Reads the user's CSV files, including those saved by a Russian Excel."""

import csv
import io
import math
from pathlib import Path

from .messages import fail


class Table:
    """Rows of a CSV file as dictionaries. names maps accepted headers to our own."""

    def __init__(self, file, names, required):
        path = Path(file)
        self.name = path.name
        if not path.is_file():
            fail("no_file", name=path)
        raw = path.read_bytes()
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = raw.decode("cp1251", errors="replace")  # Excel on Russian Windows
        first_line = next((line for line in content.splitlines() if line.strip()), "")
        self.separator = max(";\t,", key=first_line.count)
        rows = csv.reader(io.StringIO(content), delimiter=self.separator)
        self.columns, self.rows = None, []
        for row in rows:
            cells = [cell.strip() for cell in row]
            if not any(cells):
                continue
            if self.columns is None:
                self.columns = [names.get(cell.lower()) for cell in cells]
                if not set(required) <= set(self.columns):
                    fail("no_columns", name=self.name, wanted=", ".join(required), found=", ".join(cells))
                continue
            self.rows.append((rows.line_num, dict(zip(self.columns, cells))))
        if self.columns is None:
            fail("no_columns", name=self.name, wanted=", ".join(required), found="-")

    def decimal(self, cell):
        """With ";" or tabs between columns, Excel may write 0,5 for 0.5."""
        return cell.replace(",", ".") if self.separator != "," else cell

    def number(self, line, record, column):
        cell = record.get(column, "")
        try:
            value = float(self.decimal(cell))
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            fail("bad_cell", name=self.name, line=line, column=column, cell=cell)
        return value
