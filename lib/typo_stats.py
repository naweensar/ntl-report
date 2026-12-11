import re, sys, pandas as pd
sys.path.insert(0, __import__("os").path.expanduser("~/ntl/lib"))
from textnorm import normalize
FEATS = {"line_break": r"\n", "double_break": r"\n\s*\n", "bold": r"\*\*\S", "italic_star": r"(?<![\w*])\*[^*\s][^*\n]*\*",
         "md_heading": r"(?m)^\s{0,3}#{1,6}\s", "bullet": r"(?m)^\s*(?:[-*+•]|\d+[.)])\s", "em_dash": "—", "en_dash": "–",
         "curly_quote": "[“”‘’]", "ellipsis_char": "…", "double_space": r"[^\S\n]{2,}"}
def rates(s):
    return {k: round(100 * s.str.contains(p, regex=True).mean(), 2) for k, p in FEATS.items()}
tr = pd.read_csv(sys.argv[1]).text.fillna("").astype(str)
pool = pd.read_parquet(sys.argv[2], columns=["text", "model"]).text.fillna("").astype(str)
rows = {"train raw": rates(tr), "pool raw": rates(pool), "train norm": rates(tr.map(normalize)), "pool norm": rates(pool.map(normalize))}
print("% of passages containing each feature")
print(pd.DataFrame(rows).to_string())
