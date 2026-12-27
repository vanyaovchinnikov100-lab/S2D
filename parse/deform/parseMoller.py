import pdfplumber
import re
import pandas as pd
import numpy as np

def is_number(s: str) -> bool:

    try:
        float(s)
        return True
    except ValueError:
        return False
    
results = []
skip_pattern = re.compile(r'^Z=\d{,3}')
skip_pattern1 = re.compile(r'^(\(MeV\)\s)+')
skip_pattern2 = re.compile(r'^\d{2,3}\sP')
skip_pattern3 = re.compile(r'[A-Za-z]')
with pdfplumber.open("parse/deform/Moller.pdf") as pdf:
    
    # line_count=0
    for page in pdf.pages:
            text = page.extract_text()
            for line in text.splitlines():
                if skip_pattern.match(line) or skip_pattern1.match(line) or skip_pattern2.match(line) or skip_pattern3.match(line):
                    continue
                
                # print(line)
                cols = re.split(r'\s+', line.strip())

                col1 = cols[0]
                col2 = cols[1]
                col3 = cols[12]
                # print(col1,col2,col3)

                results.append((col1, col2, col3))
    # print(line_count)

def normalize_number(s):
    if isinstance(s, str):
        s = s.replace("−", "-")  # длинный минус → обычный
    return s

df = pd.DataFrame(results,columns=["N", "A", "beta"])
df = df.map(normalize_number)

df["N"] = pd.to_numeric(df["N"], errors='coerce')
df["A"] = pd.to_numeric(df["A"], errors='coerce')
df["beta"] = pd.to_numeric(df["beta"], errors='coerce')



df["N"]=df["N"].astype(np.int64)
df["A"]=df["A"].astype(np.int64)

df["Z"] = df["A"] - df["N"]


df = df.dropna(subset=["Z", "A", "beta"])

df_out = df[["Z", "A", "beta"]]
# # print(df)
df_out.to_csv("parse/deform/Moller.csv", index=False)




# ddf=pd.DataFrame(results,columns=["N", "A", "BE"])
# ddf["N"] = pd.to_numeric(ddf["N"], errors='coerce')
# ddf["A"] = pd.to_numeric(ddf["A"], errors='coerce')
# ddf["BE"] = pd.to_numeric(ddf["BE"], errors='coerce')

# ddf["N"]=ddf["N"].astype(np.int64)
# ddf["A"]=ddf["A"].astype(np.int64)

# ddf["Z"] = ddf["A"] - ddf["N"]


# ddf = ddf.dropna(subset=["A", "Z", "BE"])
# ddf_out = ddf[["A", "Z", "BE"]]
# ddf_out = ddf_out.sort_values(by="A", ascending=True).reset_index(drop=True)
# ddf_out.to_csv("parse/BEMoller.csv", index=False)