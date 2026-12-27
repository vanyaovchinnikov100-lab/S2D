import pdfplumber
import re
import pandas as pd
import numpy as np
element_Z = {
    "H":1, "He":2, "Li":3, "Be":4, "B":5, "C":6, "N":7, "O":8, "F":9, "Ne":10,
    "Na":11, "Mg":12, "Al":13, "Si":14, "P":15, "S":16, "Cl":17, "Ar":18,
    "K":19, "Ca":20, "Sc":21, "Ti":22, "V":23, "Cr":24, "Mn":25, "Fe":26, "Co":27, "Ni":28,
    "Cu":29, "Zn":30, "Ga":31, "Ge":32, "As":33, "Se":34, "Br":35, "Kr":36,
    "Rb":37, "Sr":38, "Y":39, "Zr":40, "Nb":41, "Mo":42, "Tc":43, "Ru":44, "Rh":45, "Pd":46,
    "Ag":47, "Cd":48, "In":49, "Sn":50, "Sb":51, "Te":52, "I":53, "Xe":54,
    "Cs":55, "Ba":56, "La":57, "Ce":58, "Pr":59, "Nd":60, "Pm":61, "Sm":62,
    "Eu":63, "Gd":64, "Tb":65, "Dy":66, "Ho":67, "Er":68, "Tm":69, "Yb":70,
    "Lu":71, "Hf":72, "Ta":73, "W":74, "Re":75, "Os":76, "Ir":77, "Pt":78, "Au":79, "Hg":80,
    "Tl":81, "Pb":82, "Bi":83, "Po":84, "At":85, "Rn":86,
    "Fr":87, "Ra":88, "Ac":89, "Th":90, "Pa":91, "U":92, "Np":93, "Pu":94,
    "Am":95, "Cm":96, "Bk":97, "Cf":98, "Es":99, "Fm":100, "Md":101, "No":102, "Lr":103
}
results = []
with pdfplumber.open("parse/Raman/Raman.pdf") as pdf:
    for page in pdf.pages:
        text = page.extract_text()
            
        for line in text.splitlines():
            parts = line.split()
            clean_first = re.sub(r"[^A-Za-z0-9]", "", parts[0])

            m = re.match(r"([A-Za-z]+)(\d+)", clean_first)
            if not m:
                continue

            symbol = m.group(1)
            A = int(m.group(2))

            if symbol not in element_Z:
                continue

            Z = element_Z[symbol]

            try:
                beta = float(parts[7])
                # beta2 = float(parts[8])
                # beta = (beta1/beta2)
            except (IndexError, ValueError):
                continue

            results.append((Z, A, beta))



df = pd.DataFrame(results,columns=["Z", "A", "beta"])

df["A"] = pd.to_numeric(df["A"], errors='coerce')
df["Z"] = pd.to_numeric(df["Z"], errors='coerce')
df["beta"] = pd.to_numeric(df["beta"], errors='coerce')

df=df.dropna(subset=["A","Z"])


df["A"]=df["A"].astype(np.int64)
df["Z"]=df["Z"].astype(np.int64)
df["A"]=df["A"]+df["Z"]



df = df.dropna(subset=["Z", "A", "beta"])

df_out = df[["Z", "A", "beta"]]

# print(df)
df_out.to_csv("parse/Raman/beta.csv", index=False)

