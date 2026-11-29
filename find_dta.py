import os, glob
import pandas as pd

home = os.path.expanduser("~")
roots = [os.path.join(home, d) for d in ["Downloads", "Desktop", "Documents"]]
roots.append(os.getcwd())

seen = set()
for r in roots:
    for p in glob.glob(os.path.join(r, "**", "*.dta"), recursive=True):
        p = os.path.abspath(p)
        if p in seen or os.sep + "inner" + os.sep in p:
            continue
        seen.add(p)
        mb = os.path.getsize(p) / 1e6
        print(f"\n{p}  ({mb:.1f} MB)")
        if mb > 600:
            print("  skipped: too big to load")
            continue
        try:
            labels = pd.io.stata.StataReader(p).variable_labels()
            df = pd.read_stata(p, convert_categoricals=False)
            print("  shape:", df.shape)
            name = os.path.splitext(os.path.basename(p))[0]
            out = f"columns_{name}.txt"
            with open(out, "w", encoding="utf-8") as fh:
                for c in df.columns:
                    fh.write(f"{c}\t{labels.get(c, '')}\n")
            print("  saved", out)
        except Exception as e:
            print("  error:", e)
