import csv
import re
from decimal import Decimal
from pathlib import Path

import pdfplumber


NUCLIDE = re.compile(r"^(\d+)\s+(\d+)\s+(?:\d+\s+)?[A-Za-z]{1,2}\s+")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?#?")


def main():
    directory = Path(__file__).resolve().parent
    rows = []
    with pdfplumber.open(directory / "AME2020.pdf") as pdf:
        for page in pdf.pages:
            for line in page.extract_text().splitlines():
                line = line.strip().replace("−", "-")
                nuclide = NUCLIDE.match(line)
                if nuclide is None:
                    continue

                neutron_number, proton_number = map(int, nuclide.groups())
                fields = line[nuclide.end():].split(maxsplit=2)
                # The optional Orig. field precedes the mass excess.
                mass_excess_kev = fields[0] if NUMBER.fullmatch(fields[0]) else fields[1]
                mass_excess_mev = Decimal(mass_excess_kev.rstrip("#")).scaleb(-3)
                rows.append((neutron_number + proton_number, proton_number, format(mass_excess_mev, "f")))

    with (directory / "BE.csv").open("w", encoding="ascii", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("A", "Z", "MassExcess_MeV"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
