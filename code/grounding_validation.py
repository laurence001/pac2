"""
Validation of the automated grounding measure (MiniCheck) against blind human coding.

"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

OUTPUT_FILE = "GROUNDING_VALIDATION_RESULTS.xlsx"
N_BOOT, SEED = 2000, 42

try:
    from google.colab import files as _files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    print(">>> Upload grounding_validation.csv", flush=True)
    up = _files.upload()
    if not up:
        raise SystemExit("No file received: run the cell again.")
    INPUT_FILE = list(up.keys())[0]
else:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python grounding_validation.py grounding_validation.csv")
    INPUT_FILE = sys.argv[1]

D = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False)
D["HUMAN_SUPPORT"] = D.HUMAN_SUPPORT.str.strip().str.lower()
valid = {"full", "partial", "none", "not a claim", "not accessible"}
if set(D.HUMAN_SUPPORT) - valid:
    raise SystemExit(f"Unexpected HUMAN_SUPPORT values: {sorted(set(D.HUMAN_SUPPORT) - valid)}")

# ------------------------------------------------------------ human codes
codes = (D.groupby(["PROMPT", "HUMAN_SUPPORT"]).size().unstack(fill_value=0)
         .reindex(columns=["full", "partial", "none", "not a claim", "not accessible"], fill_value=0))
codes.loc["All"] = codes.sum()
codes = codes.reset_index()

# ------------------------------------------------------------ evaluable pairs
E = D[D.HUMAN_SUPPORT.isin(["full", "partial", "none"]) & (D.MINICHECK_SUPPORT != "")].copy()
E["HUMAN"] = (E.HUMAN_SUPPORT == "full").astype(int)
E["MODEL"] = E.MINICHECK_SUPPORT.astype(int)
excluded = len(D) - len(E)
print(f"Pairs: {len(D)}; evaluable: {len(E)} (excluded: {excluded})")

rng = np.random.default_rng(SEED)
def scores(df, label):
    y, p = df.HUMAN.values, df.MODEL.values
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i]) | set(p[i])) > 1:
            boot.append(cohen_kappa_score(y[i], p[i]))
    return {"Group": label, "n": len(df),
            "Agreement_%": round(100 * (y == p).mean(), 1),
            "Kappa": round(cohen_kappa_score(y, p), 2),
            "Kappa_CI_95": f"{np.percentile(boot, 2.5):.2f}–{np.percentile(boot, 97.5):.2f}",
            "Human_supported_%": round(100 * y.mean(), 1),
            "MiniCheck_supported_%": round(100 * p.mean(), 1),
            "MiniCheck_precision_%": round(100 * tp / max(tp + fp, 1), 1),
            "MiniCheck_recall_%": round(100 * tp / max(tp + fn, 1), 1)}

summary = pd.DataFrame([scores(E, "All")] +
                       [scores(g, f"Prompt: {k}") for k, g in E.groupby("PROMPT")] +
                       [scores(g, f"Engine: {k}") for k, g in E.groupby("ENGINE")] +
                       [scores(g, f"Citation: {k}") for k, g in E.groupby("CITATION_LEVEL")])
confusion = pd.crosstab(E.HUMAN.map({1: "supported", 0: "not supported"}).rename("Human"),
                        E.MODEL.map({1: "supported", 0: "not supported"}).rename("MiniCheck"))

print("\n" + summary.to_string(index=False))
print(f"\nPartial among evaluable pairs: {100 * (E.HUMAN_SUPPORT == 'partial').mean():.1f}%")
print("Not a claim, by prompt type:", D[D.HUMAN_SUPPORT == "not a claim"].PROMPT.value_counts().to_dict())

readme = pd.DataFrame({"Note": [
    f"Input: {INPUT_FILE}. Evaluable pairs: {len(E)} of {len(D)}.",
    "Supported = 'full'; not supported = 'partial' or 'none'; 'not a claim', 'not accessible' and pairs without a "
    "MiniCheck verdict excluded.",
    "MiniCheck: paragraph-level verdict (probability > 0.5). Precision and recall take the human code as reference.",
    f"Kappa 95% CI: bootstrap, {N_BOOT} resamples, seed {SEED}."]})
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    summary.to_excel(w, sheet_name="Summary", index=False)
    codes.to_excel(w, sheet_name="Human_codes", index=False)
    confusion.to_excel(w, sheet_name="Confusion")
    E.drop(columns=["HUMAN", "MODEL"]).to_excel(w, sheet_name="Pairs_evaluated", index=False)
print(f"\nDone: {OUTPUT_FILE}")
if IN_COLAB:
    _files.download(OUTPUT_FILE)
