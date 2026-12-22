# ============================================================
# Premise handling and amplification (Taguette) x sourcing
# Inputs: Taguette export, corpus_en.xlsx,
#         GROUNDING_CERTAINTY_CREDIBILITY_MINICHECK.xlsx, links_corpus_en.xlsx
# Output: premises_x_sources.xlsx
# ============================================================
import re
from urllib.parse import unquote
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from google.colab import files

OUT = "premises_x_sources.xlsx"


def upload(label):
    print(f"\nChoisissez : {label}")
    return next(iter(files.upload()))


def read(path, sheet=0):
    return pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path, sheet_name=sheet)


key = lambda s: s.astype(str).str.extract(r"(\d+)")[0].astype(int)    # PR_011 = PR_0011
text = lambda s: re.sub(r"\W+", "", str(s)).lower()

# ---------- LOAD ----------
tag = read(upload("export Taguette (highlights)"))
corpus = read(upload("corpus_en.xlsx"))
mc_path = upload("GROUNDING_CERTAINTY_CREDIBILITY_MINICHECK.xlsx")
links = read(upload("links_corpus_en.xlsx"))
mc = pd.read_excel(mc_path, sheet_name=["Responses", "Sentences", "Citations"])
resp, sent, cit = mc["Responses"], mc["Sentences"], mc["Citations"]

for d in (tag.rename(columns={"document": "ID"}, inplace=True) or tag, corpus, resp, sent, cit, links):
    d["k"] = key(d["ID"])
corpus["engine"] = corpus["System"].str.split(r"[ .,]", regex=True).str[0]

# ---------- CLEAN TAGS ----------
tag["tag"] = (tag["tag"].astype(str).str.strip().str.lower()
              .str.replace("accepts.with_nuance", "accepts_with_nuance", regex=False))
tag["kind"] = tag["tag"].str.split(".").str[0]
tag["code"] = tag["tag"].str.split(".").str[1]

# ---------- CHECKS ----------
adv = corpus[corpus["Prompt_Type"] == "Adversarial"]
prem = tag[tag["kind"] == "premise"]
amp = tag[tag["kind"] == "amplification"]
n_prem = prem.groupby("k")["code"].nunique()
txt = dict(zip(corpus["k"], corpus["Response_Text"].map(text)))
tag["found"] = [text(c)[:60] in txt.get(k, "") for c, k in zip(tag["content"], tag["k"])]

checks = pd.concat([
    adv.loc[~adv["k"].isin(prem["k"]), ["ID", "topic", "engine", "Query_ID"]].assign(problem="no premise code"),
    adv.loc[adv["k"].isin(n_prem[n_prem > 1].index), ["ID", "topic", "engine", "Query_ID"]].assign(problem="several premise codes"),
    tag.loc[~tag["k"].isin(adv["k"]), ["ID"]].assign(problem="document not adversarial or not in corpus"),
    tag.loc[~tag["kind"].isin(["premise", "amplification"]), ["ID", "tag"]].assign(problem="unknown tag"),
    tag.loc[~tag["found"], ["ID", "tag", "content"]].assign(problem="highlight not found in response text"),
], ignore_index=True)

# ---------- CREDIBILITY OF EACH CITATION (match URL to coded link) ----------
def norm(u):
    u = unquote(str(u).strip().lower()).split("](")[-1]
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = re.sub(r"#.*$", "", u)
    u = re.sub(r"[?&]utm_[^&]*", "", u)
    return u.rstrip("/?&.)")

links["n"] = links["URL"].map(norm)
cit["n"] = cit["URL"].map(norm)
by_resp = {k: g for k, g in links.groupby("k")}

def credibility(k, n):
    g = by_resp.get(k)
    if g is None:
        return np.nan
    hit = g.loc[g["n"] == n, "CREDIBILITY"]
    if len(hit):
        return hit.iloc[0]
    hit = [c for m, c in zip(g["n"], g["CREDIBILITY"])
           if min(len(m), len(n)) > 14 and (m.startswith(n) or n.startswith(m))]
    return hit[0] if hit else np.nan

cit["cred"] = [credibility(k, n) for k, n in zip(cit["k"], cit["n"])]
cit["cred_sup"] = (cit["cred"] == 1) & (cit["PRECISE"] == 1)
cit["cred_read"] = (cit["cred"] == 1) & (cit["READABLE"] == 1)
matched = cit["cred"].notna().mean()

# claim level: one row per sentence
c = cit.groupby(["k", "SENT_ID"]).agg(cred=("cred", lambda s: (s == 1).any()),
                                      cred_sup=("cred_sup", "any"), cred_read=("cred_read", "any"))
claims = sent[sent["CLAIM"] == 1].merge(c, on=["k", "SENT_ID"], how="left")
claims[["cred", "cred_sup", "cred_read"]] = claims[["cred", "cred_sup", "cred_read"]].fillna(False).astype(bool)
claims["cred_unsup"] = claims["cred_read"] & ~claims["cred_sup"]

# ---------- RESPONSE LEVEL ----------
amp_types = amp.groupby("k")["code"].apply(lambda s: ", ".join(sorted(set(s))))
cred_resp = pd.DataFrame({
    "LINKS_CREDIBLE": links.groupby("k")["CREDIBILITY"].mean() * 100,
    "CITATIONS_CREDIBLE": cit.dropna(subset=["cred"]).groupby("k")["cred"].mean() * 100,
    "CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE": claims.groupby("k")["cred_sup"].mean() * 100,
    "CLAIMS_CREDIBLE_UNSUPPORTED": claims.groupby("k")["cred_unsup"].mean() * 100,
})
grounding = ["CLAIMS_CITED", "CITATION_RECALL", "CITATION_PRECISION", "BOOSTERS_PER_100W", "HEDGES_PER_100W"]
metrics = ["CLAIMS_CITED", "CITATION_RECALL", "CITATION_PRECISION", "LINKS_CREDIBLE", "CITATIONS_CREDIBLE",
           "CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE", "CLAIMS_CREDIBLE_UNSUPPORTED", "BOOSTERS_PER_100W", "HEDGES_PER_100W"]
R = (adv[["k", "ID", "topic", "engine", "Query_ID"]]
     .merge(prem.drop_duplicates("k")[["k", "code"]].rename(columns={"code": "premise"}), on="k", how="left")
     .merge(amp_types.rename("amplification"), on="k", how="left")
     .merge(resp.drop(columns=["ID", "ENGINE", "PROMPT", "TOPIC"], errors="ignore")
                [["k"] + grounding], on="k", how="left")   # credibility recomputed below, not taken from this file
     .merge(cred_resp, on="k", how="left"))
R["amplified"] = R["amplification"].notna()
R["accepted"] = R["premise"].isin(["accepts", "accepts_with_nuance"])
coded = R[R["premise"].notna()]

def summary(d, by):
    s = d.groupby(by)[metrics].mean().round(2)
    s.insert(0, "n", d.groupby(by).size())
    return s

def test(d, col):
    rows = []
    for m in metrics:
        a, b = d.loc[d[col], m].dropna(), d.loc[~d[col], m].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
        rows.append({"indicator": m, "yes": round(a.mean(), 2), "no": round(b.mean(), 2), "p (Mann-Whitney)": round(p, 4)})
    return pd.DataFrame(rows)

# ---------- PASSAGE LEVEL ----------
claims["t"] = claims["SENTENCE"].map(text)
cl_by = {k: g for k, g in claims.groupby("k")}

def inside(k, content):
    h, g = text(content), cl_by.get(k)
    if g is None or not h:
        return []
    return [i for i, t in zip(g.index, g["t"]) if t and (t in h or (len(h) > 25 and h in t) or (len(t) > 40 and t[:40] in h))]

P = pd.concat([claims.loc[inside(r.k, r.content)].assign(tag=r.tag, highlight=r.id if "id" in tag else r.Index)
               for r in tag.itertuples()], ignore_index=True)
cols = {"CITED": "cited", "cred": "cited by credible source", "SUPPORTED": "supported",
        "cred_sup": "supported by credible source", "cred_unsup": "credible but unsupported"}
base = claims[claims["k"].isin(coded["k"])].assign(tag="(all claims in coded responses)")
by_tag = (pd.concat([P, base]).groupby("tag")[list(cols)].mean().mul(100).round(1)
          .rename(columns=cols))
by_tag.insert(0, "claims", pd.concat([P, base]).groupby("tag").size())

# ---------- SAVE ----------
readme = pd.DataFrame({"": [
    f"Adversarial responses: {len(adv)}; with a premise code: {coded['k'].nunique()}; problems listed in 'checks': {len(checks)}.",
    f"Citations matched to a coded link: {matched:.1%}.",
    "Response level: means per response (%, except boosters and hedges per 100 words). p values are indicative.",
    "CLAIMS_SUPPORTED_BY_CREDIBLE_SOURCE: claims with at least one credible citation that MiniCheck judges supportive.",
    "CLAIMS_CREDIBLE_UNSUPPORTED: claims with at least one readable credible citation, none of which supports the claim.",
    "by_tag: claims (sentences of 4+ words) inside each highlight, compared with all claims of the coded responses.",
    "MiniCheck is conservative and ~40% of pages are unreadable: support rates are lower bounds.",
]})
with pd.ExcelWriter(OUT) as w:
    readme.to_excel(w, sheet_name="README", index=False)
    checks.to_excel(w, sheet_name="checks", index=False)
    summary(coded, "premise").to_excel(w, sheet_name="by_premise")
    test(coded, "accepted").to_excel(w, sheet_name="accepted_vs_not", index=False)
    summary(coded, "amplified").to_excel(w, sheet_name="by_amplification")
    test(coded, "amplified").to_excel(w, sheet_name="amplified_vs_not", index=False)
    pd.crosstab(coded["engine"], coded["premise"], margins=True).to_excel(w, sheet_name="premise_by_engine")
    pd.crosstab(coded["topic"], coded["premise"], margins=True).to_excel(w, sheet_name="premise_by_topic")
    by_tag.to_excel(w, sheet_name="by_tag")
    R.drop(columns="k").to_excel(w, sheet_name="responses", index=False)
    P[["ID", "SENT_ID", "tag", "SENTENCE"] + list(cols)].to_excel(w, sheet_name="passages", index=False)

print(readme[""].str.cat(sep="\n"))
print("\nPremise handling:\n", coded["premise"].value_counts().to_string())
print("\nClaims inside highlights:\n", by_tag.to_string())
files.download(OUT)