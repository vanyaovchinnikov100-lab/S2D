"""Ground-state mass excesses (MeV) from Tables 1 and 3 of heavy.pdf."""

import csv
import re
from pathlib import Path

import pdfplumber


def read_table(pdf, pages, table, count):
    masses = {}
    z = None
    for number in pages:
        page = pdf.pages[number - 1]
        text = page.extract_text().replace("−", "-")
        if not re.search(rf"^Table{table}\b", text, re.MULTILINE):
            raise ValueError(f"Expected Table {table} on page {number}")
        for line in text.splitlines():
            if re.fullmatch(r"Z=\d+", line):
                z = int(line[2:])
                continue
            if not re.match(r"^\d+\s+\d+\s", line):
                continue
            fields = line.split()
            if table == 3:
                z = int(fields.pop(0))
            n, a = map(int, fields[:2])
            value = fields[2]
            if z != a - n or (a, z) in masses or not re.fullmatch(r"-?\d+\.\d{2}", value):
                raise ValueError(f"Unexpected row on page {number}: {line}")
            masses[a, z] = value
        page.close()
    if len(masses) != count:
        raise ValueError(f"Table {table}: expected {count} nuclei, found {len(masses)}")
    return masses


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    with pdfplumber.open(directory / "heavy.pdf") as pdf:
        masses = read_table(pdf, range(20, 39), 1, 1305)
        actinides = read_table(pdf, range(58, 60), 3, 75)
    for key in masses.keys() & actinides.keys():
        if masses[key] != actinides[key]:
            raise ValueError(f"Inconsistent mass excess for {key}")
    masses.update(actinides)
    with (directory / "BEHeavy.csv").open("w", encoding="ascii", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("A", "Z", "MassExcess_MeV"))
        for (a, z), value in sorted(masses.items()):
            writer.writerow((a, z, value))
    print(f"Ground-state masses: {len(masses)}")
