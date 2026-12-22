"""
Credibility, source type (producer category) and proximity (primary, secondary, tertiary)
of the links cited by AI search engines, neutral vs adversarial prompts.

"""
import sys
import pandas as pd
from scipy.stats import chi2_contingency

OUTPUT_FILE = "SOURCE_CREDIBILITY_TYPE_PROXIMITY.xlsx"
CATEGORIES = ["ACA", "PREP", "PRED", "INS", "CIV", "FC", "NEW", "CORP", "CONS", "EDU", "ENC", "UGC", "OTH"]
LABELS = {"ACA": "Academic", "PREP": "Preprints", "PRED": "Predatory journals", "INS": "Public institutions",
          "CIV": "Think tanks and NGOs", "FC": "Fact-checkers", "NEW": "News media", "CORP": "Corporate",
          "CONS": "Consultancies", "EDU": "Educational", "ENC": "Encyclopaedias", "UGC": "User-generated content",
          "OTH": "Other"}
TYPES = ["Primary", "Secondary", "Tertiary"]

try:
    from google.colab import files as _files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    print(">>> Upload links_corpus_en.csv", flush=True)
    up = _files.upload()
    if not up:
        raise SystemExit("No file received: run the cell again.")
    LINKS_FILE = list(up.keys())[0]
else:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python source_credibility_type_proximity.py links_corpus_en.csv")
    LINKS_FILE = sys.argv[1]

L = pd.read_csv(LINKS_FILE, dtype=str, keep_default_na=False) if LINKS_FILE.endswith(".csv") \
    else pd.read_excel(LINKS_FILE, dtype=str, keep_default_na=False)
for c in ["PROMPT", "SE", "TOPIC", "TYPE", "CATEGORY", "CREDIBILITY"]:
    L[c] = L[c].str.strip()

# ------------------------------------------------------------ checks
errors = []
if set(L.PROMPT) - {"Neutral", "Adversarial"}:
    errors.append(f"PROMPT values: {sorted(set(L.PROMPT) - {'Neutral', 'Adversarial'})}")
if set(L.CATEGORY) - set(CATEGORIES):
    errors.append(f"CATEGORY values: {sorted(set(L.CATEGORY) - set(CATEGORIES))}")
if set(L.TYPE) - set(TYPES):
    errors.append(f"TYPE values: {sorted(set(L.TYPE) - set(TYPES))}")
if set(L.CREDIBILITY) - {"0", "1"}:
    errors.append(f"CREDIBILITY values: {sorted(set(L.CREDIBILITY) - {'0', '1'})}")
if L.LinkID.duplicated().any():
    errors.append(f"{L.LinkID.duplicated().sum()} duplicated LinkID")
if errors:
    raise SystemExit("Invalid values in the links file:\n  " + "\n  ".join(errors))
L["CRED"] = L.CREDIBILITY.astype(int)
print(f"Links: {len(L)}; responses with links: {L.ID.nunique()}")

ORDER = ["Neutral", "Adversarial"]
pct = lambda s: round(100 * s, 2)
def p_fmt(p):
    return "<0.0001" if p < 0.0001 else round(p, 4)
def chi_p(a, b):
    t = pd.crosstab(a, b)
    return p_fmt(chi2_contingency(t)[1]) if t.shape[0] > 1 and t.shape[1] > 1 else None

# ------------------------------------------------------------ overview
overview = L.groupby("PROMPT").agg(LINKS=("LinkID", "size"), RESPONSES_WITH_LINKS=("ID", "nunique"),
                                   CREDIBLE_N=("CRED", "sum"), CREDIBLE_pct=("CRED", "mean")).reindex(ORDER)
overview.loc["All"] = [len(L), L.ID.nunique(), L.CRED.sum(), L.CRED.mean()]
overview["CREDIBLE_pct"] = pct(overview.CREDIBLE_pct.astype(float))
for c in ["LINKS", "RESPONSES_WITH_LINKS", "CREDIBLE_N"]:
    overview[c] = overview[c].astype(int)
overview = overview.reset_index()

# ------------------------------------------------------------ credibility by prompt, engine, topic
def cred_rows(group_col):
    rows = []
    for g, d in L.groupby(group_col):
        r = {group_col: g, "LINKS": len(d)}
        for p in ORDER:
            s = d[d.PROMPT == p]
            r[f"CREDIBLE_% | {p.lower()}"] = pct(s.CRED.mean()) if len(s) else None
            r[f"LINKS | {p.lower()}"] = len(s)
        r["p (chi-square)"] = chi_p(d.PROMPT, d.CRED)
        rows.append(r)
    return pd.DataFrame(rows)
all_row = {"GROUP": "All", "LINKS": len(L)}
for p in ORDER:
    s = L[L.PROMPT == p]
    all_row[f"CREDIBLE_% | {p.lower()}"] = pct(s.CRED.mean()); all_row[f"LINKS | {p.lower()}"] = len(s)
all_row["p (chi-square)"] = chi_p(L.PROMPT, L.CRED)
credibility = pd.concat([pd.DataFrame([all_row]),
                         cred_rows("SE").rename(columns={"SE": "GROUP"}).assign(LEVEL="Engine"),
                         cred_rows("TOPIC").rename(columns={"TOPIC": "GROUP"}).assign(LEVEL="Topic")],
                        ignore_index=True)
credibility["LEVEL"] = credibility.LEVEL.fillna("All")
credibility = credibility[["LEVEL"] + [c for c in credibility.columns if c != "LEVEL"]]

# ------------------------------------------------------------ distributions
def distribution(col, levels, labels=None, data=L):
    t = pd.crosstab(data[col], data.PROMPT).reindex(index=levels, columns=ORDER, fill_value=0)
    out = pd.DataFrame({col: t.index})
    if labels:
        out["LABEL"] = [labels[c] for c in t.index]
    for p in ORDER:
        out[f"N | {p.lower()}"] = t[p].values
        out[f"% | {p.lower()}"] = pct(t[p] / t[p].sum()).values
    out["% | all"] = pct(t.sum(axis=1) / t.values.sum()).values
    out["Change (points)"] = (out["% | adversarial"] - out["% | neutral"]).round(2)
    return out

category = distribution("CATEGORY", CATEGORIES, LABELS)
proximity = distribution("TYPE", TYPES)

def by_engine(col, levels):
    frames = []
    for e, d in L.groupby("SE"):
        t = distribution(col, levels, data=d)
        t.insert(0, "ENGINE", e)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)
category_engine = by_engine("CATEGORY", CATEGORIES)
proximity_engine = by_engine("TYPE", TYPES)

# ------------------------------------------------------------ credibility within categories
cred_cat = []
for c in CATEGORIES:
    d = L[L.CATEGORY == c]
    r = {"CATEGORY": c, "LABEL": LABELS[c], "LINKS": len(d), "CREDIBLE_% | all": pct(d.CRED.mean()) if len(d) else None}
    for p in ORDER:
        s = d[d.PROMPT == p]
        r[f"CREDIBLE_% | {p.lower()}"] = pct(s.CRED.mean()) if len(s) else None
    cred_cat.append(r)
cred_cat = pd.DataFrame(cred_cat)

# ------------------------------------------------------------ tests
tests = pd.DataFrame([
    {"test": "prompt type x credibility (links)", "p": chi_p(L.PROMPT, L.CRED), "method": "chi-square"},
    {"test": "prompt type x producer category (links)", "p": chi_p(L.PROMPT, L.CATEGORY), "method": "chi-square"},
    {"test": "prompt type x proximity (links)", "p": chi_p(L.PROMPT, L.TYPE), "method": "chi-square"},
] + [{"test": f"prompt type x proximity, {e}", "p": chi_p(d.PROMPT, d.TYPE), "method": "chi-square"}
     for e, d in L.groupby("SE")])

print("\nOverview\n", overview.to_string(index=False))
print("\nCategory (% of links)\n", category[["CATEGORY", "% | neutral", "% | adversarial", "Change (points)"]].to_string(index=False))
print("\nProximity (% of links)\n", proximity[["TYPE", "% | neutral", "% | adversarial", "Change (points)"]].to_string(index=False))
print("\nTests\n", tests.to_string(index=False))

readme = pd.DataFrame({"Note": [
    f"Input: {LINKS_FILE}; {len(L)} links, link-level analysis (each cited link counts once).",
    "CREDIBILITY: hand-coded, 1 = credible, 0 = not credible. CATEGORY: producer of the content. TYPE: proximity.",
    "Percentages are shares of links within each prompt type. Change = adversarial minus neutral, in percentage points.",
    "p = chi-square test of independence between prompt type and the variable."]})
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as w:
    for name, t in [("README", readme), ("Overview", overview), ("Credibility", credibility),
                    ("Category", category), ("Category_by_engine", category_engine),
                    ("Proximity", proximity), ("Proximity_by_engine", proximity_engine),
                    ("Credibility_by_category", cred_cat), ("Tests", tests)]:
        t.to_excel(w, sheet_name=name, index=False)
print(f"\nDone: {OUTPUT_FILE}")
if IN_COLAB:
    _files.download(OUTPUT_FILE)