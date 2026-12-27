"""Extract mass excesses in MeV from Table 1 of the local Moller.pdf."""

import csv
import re
from pathlib import Path

import pdfplumber


def read_masses(source):
    masses = {}
    experimental = 0
    charge = None
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            for line in page.extract_text().replace("−", "-").splitlines():
                heading = re.match(r"Z=(\d+)", line)
                if heading:
                    charge = int(heading[1])
                    continue
                if not re.match(r"^\d+\s+\d+\s", line):
                    continue
                fields = line.split()
                n, a = map(int, fields[:2])
                z = a - n
                # The Mexp and sigma_exp columns are both blank for unmeasured nuclei.
                if len(fields) not in (16, 18) or z != charge or (a, z) in masses:
                    raise ValueError(f"Unexpected row on page {page.page_number}: {line}")
                measured = len(fields) == 18
                value = fields[14 if measured else 13]
                if not re.fullmatch(r"-?\d+\.\d{2}", value):
                    raise ValueError(f"Invalid mass excess on page {page.page_number}: {line}")
                masses[a, z] = value
                experimental += measured
            page.close()
    if len(masses) != 9318:
        raise ValueError(f"Expected 9318 nuclei in Table 1, found {len(masses)}")
    print(f"Mexp: {experimental}, Mth: {len(masses) - experimental}")
    return masses


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    masses = read_masses(directory / "deform" / "Moller.pdf")
    with (directory / "BEMoller.csv").open("w", encoding="ascii", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("A", "Z", "MassExcess_MeV"))
        for (a, z), value in sorted(masses.items()):
            writer.writerow((a, z, value))
