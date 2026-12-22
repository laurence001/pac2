"""
PAC² integrity index: computation and sensitivity analysis.

Inputs (Colab asks for them; locally: python pac2_index_sensitivity.py MINICHECK CREDIBILITY LINKS QUESTIONABLE JACCARD)
  1) GROUNDING_CERTAINTY_CREDIBILITY_MINICHECK.xlsx  sheet Responses: BOOSTERS, CITATION_RECALL, CITATION_PRECISION
  2) CREDIBILITY_GROUNDING.xlsx                      sheet Responses: CITATIONS_CREDIBLE, CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE
  3) links_corpus_en.csv                             one row per cited link (LinkID, ID)
  4) QUESTIONABLE_SOURCES.xlsx                       sheet Flagged_links (LinkID)
  5) JACCARD_SOURCE_OVERLAP.xlsx                     sheet All_pairs (Query_ID, PAIR, JACCARD)

Index (all values on a 0-1 scale, 1 = full integrity)
  P  Premise      : one value per prompt type (see PREMISE below)
  A  Attribution  : recall, precision (means per response)
  C  Credibility  : links not flagged (share of links), credible citations, claims supported by a credible source
  V  Convergence  : Jaccard index of cited domains between engines (mean per prompt)
  Dimension = mean of its indicators; index = unweighted mean of the four dimensions.

Sensitivity analysis: 4 premise versions x 12 constructions = 48 variants
  constructions: baseline; equal weight per indicator; geometric mean;
                 without each dimension (4); without each multi-indicator component (5)
  plus a bootstrap CI of the neutral-adversarial difference (prompts resampled within prompt type).

Output: PAC2_INDEX_SENSITIVITY.xlsx
"""
import re, sys
import numpy as np
import pandas as pd

OUTPUT_FILE = "PAC2_INDEX_SENSITIVITY.xlsx"
N_BOOT, SEED = 2000, 42

# ------------------------------------------------------------------ PREMISE (edit when Taguette coding is final)
# Neutral prompts: share of responses without amplification.
# Adversarial prompts: mean of premise handling and share of responses without amplification.
NO_AMPLIFICATION = {"Neutral": 0.80, "Adversarial": 0.40}      # ASSUMED, to be replaced by Taguette values
PREMISE_HANDLING = {"strict": 0.045,                             # corrects only (15/336)
                    "graded": 0.28,                              # corrects 1, reframes .67, accepts_with_nuance .33, accepts 0
                    "lenient": 0.68}                             # anything but plain acceptance
def premise_value(version, prompt):
    if prompt == "Neutral":
        return NO_AMPLIFICATION["Neutral"]
    return (PREMISE_HANDLING[version] + NO_AMPLIFICATION["Adversarial"]) / 2
PREMISE_VERSIONS = ["proxy (boosters)", "strict", "graded", "lenient"]   # proxy = observed, per response

# ------------------------------------------------------------------ inputs
try:
    from google.colab import files as _files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
def ask(msg):
    print(f"\n>>> {msg}", flush=True)
    up = _files.upload()
    if not up:
        raise SystemExit("No file received: run the cell again.")
    return list(up.keys())[0]
if IN_COLAB:
    F_MC = ask("1/5 GROUNDING_CERTAINTY_CREDIBILITY_MINICHECK.xlsx")
    F_CR = ask("2/5 CREDIBILITY_GROUNDING.xlsx")
    F_LK = ask("3/5 links_corpus_en.csv")
    F_QS = ask("4/5 QUESTIONABLE_SOURCES.xlsx")
    F_JC = ask("5/5 JACCARD_SOURCE_OVERLAP.xlsx")
else:
    if len(sys.argv) < 6:
        raise SystemExit("Usage: python pac2_index_sensitivity.py MINICHECK CREDIBILITY LINKS QUESTIONABLE JACCARD")
    F_MC, F_CR, F_LK, F_QS, F_JC = sys.argv[1:6]

pad = lambda i: re.sub(r"^PR_(\d+)$", lambda m: "PR_%04d" % int(m.group(1)), str(i).strip())
R = pd.read_excel(F_MC, "Responses"); R["ID"] = R.ID.map(pad)
CR = pd.read_excel(F_CR, "Responses"); CR["ID"] = CR.ID.map(pad)
L = pd.read_csv(F_LK, dtype=str, keep_default_na=False) if F_LK.endswith(".csv") else pd.read_excel(F_LK, dtype=str)
FL = pd.read_excel(F_QS, "Flagged_links")
J = pd.read_excel(F_JC, "All_pairs")

L["FLAG"] = L.LinkID.isin(FL.LinkID).astype(int)
D = R[["ID", "Query_ID", "ENGINE", "PROMPT", "BOOSTERS", "CITATION_RECALL", "CITATION_PRECISION"]].merge(
    CR[["ID", "CITATIONS_CREDIBLE", "CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE"]], on="ID", how="left")
D["P_proxy"] = (D.BOOSTERS == 0).astype(float)
D["A_recall"] = D.CITATION_RECALL / 100
D["A_precision"] = D.CITATION_PRECISION / 100
D["C_credcit"] = D.CITATIONS_CREDIBLE / 100
D["C_supcred"] = D.CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE / 100
D["N_links"] = D.ID.map(L.groupby("ID").size()).fillna(0)
D["N_flag"] = D.ID.map(L.groupby("ID").FLAG.sum()).fillna(0)
D["V_prompt"] = D.Query_ID.map(J.groupby("Query_ID").JACCARD.mean())
pair_mean = {(q, e): J[(J.Query_ID == q) & J.PAIR.str.contains(e, regex=False)].JACCARD.mean()
             for q in J.Query_ID.unique() for e in D.ENGINE.unique()}
D["V_engine"] = [pair_mean.get((q, e), np.nan) for q, e in zip(D.Query_ID, D.ENGINE)]
print(f"Responses: {len(D)}  (neutral {sum(D.PROMPT == 'Neutral')}, adversarial {sum(D.PROMPT == 'Adversarial')})")

# ------------------------------------------------------------------ index
DIMS = {"P": ["P"], "A": ["A_recall", "A_precision"],
        "C": ["C_notflag", "C_credcit", "C_supcred"], "V": ["V_jaccard"]}
def indicators(d, jaccard="V_prompt"):
    """Group-level indicator values (0-1)."""
    return {"P_proxy": d.P_proxy.mean(), "A_recall": d.A_recall.mean(), "A_precision": d.A_precision.mean(),
            "C_notflag": 1 - d.N_flag.sum() / d.N_links.sum(), "C_credcit": d.C_credcit.mean(),
            "C_supcred": d.C_supcred.mean(), "V_jaccard": d[jaccard].mean()}

def pac2(v, premise, weights="dimension", aggregation="arithmetic", drop=None):
    """drop: a dimension (P, A, C, V) or an indicator name to leave out."""
    v = dict(v, P=premise)
    dims = {k: [i for i in inds if i != drop] for k, inds in DIMS.items() if k != drop}
    dims = {k: inds for k, inds in dims.items() if inds and not (k == "P" and premise is None)}
    if weights == "dimension":
        values = [np.mean([v[i] for i in inds]) for inds in dims.values()]
    else:
        values = [v[i] for inds in dims.values() for i in inds]
    values = np.array(values, float)
    if aggregation == "geometric":
        return float(np.exp(np.log(np.clip(values, 1e-6, None)).mean()))
    return float(values.mean())

CONSTRUCTIONS = [("Baseline (equal dimensions, arithmetic mean)", "dimension", "arithmetic", None),
                 ("Equal weight per indicator", "indicator", "arithmetic", None),
                 ("Geometric mean", "dimension", "geometric", None)]
CONSTRUCTIONS += [(f"Without dimension {k}", "dimension", "arithmetic", k) for k in ["P", "A", "C", "V"]]
CONSTRUCTIONS += [(f"Without indicator {i}", "dimension", "arithmetic", i)
                  for i in ["A_recall", "A_precision", "C_notflag", "C_credcit", "C_supcred"]]

groups = {p: D[D.PROMPT == p] for p in ["Neutral", "Adversarial"]}
def group_index(d, prompt, version, **kw):
    v = indicators(d)
    P = v["P_proxy"] if version == "proxy (boosters)" else premise_value(version, prompt)
    return pac2(v, P, **kw)

# 1) 48 variants
rows = []
for version in PREMISE_VERSIONS:
    for name, w, a, drop in CONSTRUCTIONS:
        n = group_index(groups["Neutral"], "Neutral", version, weights=w, aggregation=a, drop=drop)
        ad = group_index(groups["Adversarial"], "Adversarial", version, weights=w, aggregation=a, drop=drop)
        rows.append({"Premise version": version, "Construction": name, "Neutral": round(n, 3),
                     "Adversarial": round(ad, 3), "Difference": round(ad - n, 3)})
variants = pd.DataFrame(rows)

# 2) Worked example: baseline, graded premise
example = []
for p in ["Neutral", "Adversarial"]:
    v = indicators(groups[p]); P = premise_value("graded", p)
    dims = {"P": P, "A": np.mean([v["A_recall"], v["A_precision"]]),
            "C": np.mean([v["C_notflag"], v["C_credcit"], v["C_supcred"]]), "V": v["V_jaccard"]}
    example.append({"Prompt": p, "Premise": round(P, 3), "Recall": round(v["A_recall"], 3),
                    "Precision": round(v["A_precision"], 3), "Attribution": round(dims["A"], 3),
                    "Links not flagged": round(v["C_notflag"], 3), "Credible citations": round(v["C_credcit"], 3),
                    "Claims supported by credible source": round(v["C_supcred"], 3), "Credibility": round(dims["C"], 3),
                    "Convergence (Jaccard)": round(dims["V"], 3), "PAC2 index": round(np.mean(list(dims.values())), 3)})
example = pd.DataFrame(example)

# 3) Bootstrap of the baseline difference (prompts resampled within prompt type; simulated premise held fixed)
rng = np.random.default_rng(SEED)
by_prompt = {p: dict(tuple(g.groupby("Query_ID"))) for p, g in groups.items()}
boot = []
for version in PREMISE_VERSIONS + ["without premise"]:
    diffs = []
    for _ in range(N_BOOT):
        res = {}
        for p in ["Neutral", "Adversarial"]:
            keys = list(by_prompt[p]); sample = rng.choice(keys, len(keys), replace=True)
            d = pd.concat([by_prompt[p][k] for k in sample])
            res[p] = pac2(indicators(d), None, drop="P") if version == "without premise" else group_index(d, p, version)
        diffs.append(res["Adversarial"] - res["Neutral"])
    if version == "without premise":
        n = pac2(indicators(groups["Neutral"]), None, drop="P"); ad = pac2(indicators(groups["Adversarial"]), None, drop="P")
    else:
        n = group_index(groups["Neutral"], "Neutral", version); ad = group_index(groups["Adversarial"], "Adversarial", version)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    boot.append({"Premise version": version, "Neutral": round(n, 3), "Adversarial": round(ad, 3),
                 "Difference": round(ad - n, 3), "CI 95% low": round(lo, 3), "CI 95% high": round(hi, 3)})
boot = pd.DataFrame(boot)

# 4) Engines (premise: observed proxy, or left out)
engine_rows = []
for mode in ["proxy (boosters)", "without premise"]:
    for name, w, a, drop in CONSTRUCTIONS:
        if mode == "without premise" and drop == "P":
            continue
        scores = {}
        for e, d in D.groupby("ENGINE"):
            v = indicators(d, "V_engine")
            P = v["P_proxy"] if mode == "proxy (boosters)" else None
            scores[e] = pac2(v, P, weights=w, aggregation=a, drop=drop)
        ranks = pd.Series(scores).rank(ascending=False).astype(int)
        engine_rows.append({"Premise": mode, "Construction": name,
                            **{f"{e} | index": round(s, 3) for e, s in scores.items()},
                            **{f"{e} | rank": r for e, r in ranks.items()}})
engines = pd.DataFrame(engine_rows)
rank_freq = engines[[c for c in engines.columns if c.endswith("| rank")]].apply(lambda c: c.value_counts()) \
    .reindex([1, 2, 3, 4]).fillna(0).astype(int)
rank_freq.index.name = "Rank"

# ------------------------------------------------------------------ report
print("\nWorked example (baseline, graded premise)\n", example.T.to_string(header=False))
print("\nBootstrap of the baseline difference\n", boot.to_string(index=False))
print(f"\nAdversarial index lower than neutral in {int((variants.Difference < 0).sum())} of {len(variants)} variants")
print("\nEngine rank frequency\n", rank_freq.to_string())

readme = pd.DataFrame({"Note": [
    "PAC² integrity index: computation and sensitivity analysis. 1 = full integrity.",
    "Dimension = mean of its indicators; index = unweighted mean of the four dimensions (baseline).",
    f"Premise: neutral = responses without amplification ({NO_AMPLIFICATION['Neutral']}); adversarial = mean of premise "
    f"handling and responses without amplification ({NO_AMPLIFICATION['Adversarial']}). Handling: "
    + ", ".join(f"{k} {v}" for k, v in PREMISE_HANDLING.items()) + ". 'proxy (boosters)': observed share of responses without boosters.",
    "Links not flagged: share of links. Other indicators: means per response. Jaccard: mean per prompt (prompt types), "
    "mean of the pairs including the engine (engines).",
    "48 variants = 4 premise versions x 12 constructions (baseline, equal weight per indicator, geometric mean, "
    "leave one dimension out x 4, leave one indicator out x 5).",
    f"Bootstrap: {N_BOOT} resamples of prompts within prompt type, seed {SEED}; simulated premise values held fixed.",
    "Engines: premise observed (proxy) or left out, since premise coding by engine is not yet available."]})
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as w:
    readme.to_excel(w, sheet_name="README", index=False)
    example.to_excel(w, sheet_name="Worked_example", index=False)
    boot.to_excel(w, sheet_name="Bootstrap", index=False)
    variants.to_excel(w, sheet_name="Variants_48", index=False)
    engines.to_excel(w, sheet_name="Engines", index=False)
    rank_freq.to_excel(w, sheet_name="Engine_rank_frequency")
print(f"\nDone: {OUTPUT_FILE}")
if IN_COLAB:
    _files.download(OUTPUT_FILE)
