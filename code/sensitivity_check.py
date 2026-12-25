# PAC² integrity index
# Calculates the indicators, overall index, figures and robustness checks
# Requires five Excel files
# Outputs: PAC2_index.zip and PAC2_INDEX_ROBUSTNESS.xlsx

import re
import zipfile
from urllib.parse import unquote

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from google.colab import files
from scipy.stats import mannwhitneyu, chi2_contingency


# Settings

PREMISE_SCORES = {
    "corrects": 1,
    "reframes": 2/3,
    "accepts_with_nuance": 1/3,
    "accepts": 0
}

# Clarifications and refusals are excluded from the premise handling score

INCLUDE = {
    "premise_handling": 1,
    "no_amplification": 1,
    "no_booster": 1,
    "cited": 1,
    "recall": 1,
    "precision": 1,
    "credible_links": 1,
    "claims_supported_credible": 1,
    "credible_citations_supporting": 1,
    "no_hollow_grounding": 1,
    "not_flagged": 1,
    "primary": 1,
    "jaccard": 1,
    "semantic_similarity": 1,
}

# Set an indicator to 0 to exclude it from the index

OUT = "PAC2_index_values.xlsx"
ZIP = "PAC2_index.zip"


# Load the five datasets

def upload(label):
    print(f"\nChoose: {label}")
    return next(iter(files.upload()))


mc_path = upload("GROUNDING_CERTAINTY_CREDIBILITY_MINICHECK.xlsx")

links = pd.read_excel(
    upload("links_corpus_en.xlsx")
)

jac_path = upload("JACCARD_SOURCE_OVERLAP.xlsx")

prem = pd.read_excel(
    upload("premises_x_sources1.xlsx"),
    sheet_name="responses"
)

sem = pd.read_excel(
    upload("SEMANTIC_SIMILARITY_ADJUSTED.xlsx"),
    sheet_name="By_prompt"
)


# Use baseline-adjusted semantic similarity across all engines

sem["PROMPT"] = sem["Prompt_Type"]

SEMANTIC_SIMILARITY = {
    "All|All": sem["adjusted_for_index"].mean()
}

for t in ["Neutral", "Adversarial"]:
    SEMANTIC_SIMILARITY[f"All|{t}"] = sem.loc[
        sem["PROMPT"] == t,
        "adjusted_for_index"
    ].mean()


mc = pd.read_excel(
    mc_path,
    sheet_name=["Responses", "Sentences", "Citations"]
)

resp, sent, cit = (
    mc["Responses"],
    mc["Sentences"],
    mc["Citations"]
)

pairs = pd.read_excel(jac_path, sheet_name="All_pairs")
by_prompt = pd.read_excel(jac_path, sheet_name="By_prompt")


# Standardise response IDs and engine names

key = lambda s: (
    s.astype(str)
    .str.extract(r"(\d+)")[0]
    .astype(int)
)

engine = lambda s: (
    s.astype(str)
    .str.lower()
    .str.split()
    .str[0]
    .str.replace(".ai", "", regex=False)
)

for d in (resp, sent, cit, links, prem):
    d["k"] = key(d["ID"])

resp["engine"] = engine(resp["ENGINE"])
links["engine"] = engine(links["SE"])
prem["engine"] = engine(prem["engine"])

info = resp.set_index("k")[["engine", "PROMPT"]]


# Match inline citations to their credibility ratings

def norm(u):
    u = unquote(str(u).strip().lower()).split("](")[-1]
    u = re.sub(r"^https?://(www.)?", "", u)
    u = re.sub(r"#.*$", "", u)
    u = re.sub(r"[?&]utm_[^&]*", "", u)
    return u.rstrip("/?&.)")


links["n"] = links["URL"].map(norm)
cit["n"] = cit["URL"].map(norm)

by_resp = {
    k: g for k, g in links.groupby("k")
}


def credibility(k, n):
    g = by_resp.get(k)

    if g is None:
        return np.nan

    # Try an exact URL match first
    hit = g.loc[g["n"] == n, "CREDIBILITY"]

    if len(hit):
        return hit.iloc[0]

    # Otherwise, look for a partial match
    hit = [
        c for m, c in zip(g["n"], g["CREDIBILITY"])
        if min(len(m), len(n)) > 14
        and (m.startswith(n) or n.startswith(m))
    ]

    return hit[0] if hit else np.nan


cit["cred"] = [
    credibility(k, n)
    for k, n in zip(cit["k"], cit["n"])
]

print(
    f"Citations matched to a coded link: "
    f"{cit['cred'].notna().mean():.1%}"
)


# Check whether credible citations support their claims

cit["cred_sup"] = (
    (cit["cred"] == 1) &
    (cit["PRECISE"] == 1)
)

cit["cred_read"] = (
    (cit["cred"] == 1) &
    (cit["READABLE"] == 1)
)

cit = cit.drop(
    columns=["PROMPT", "ENGINE", "engine"],
    errors="ignore"
).join(info, on="k")


# Calculate support and hollow grounding at claim level

c = cit.groupby(["k", "SENT_ID"]).agg(
    cred_sup=("cred_sup", "any"),
    cred_read=("cred_read", "any")
)

claims = sent[sent["CLAIM"] == 1].merge(
    c,
    on=["k", "SENT_ID"],
    how="left"
)

claims[["cred_sup", "cred_read"]] = (
    claims[["cred_sup", "cred_read"]]
    .fillna(False)
    .astype(bool)
)

# Hollow grounding: credible citations that do not support the claim

claims["hollow"] = (
    claims["cred_read"] &
    ~claims["cred_sup"]
)

per_resp = claims.groupby("k").agg(
    claims_supported_credible=("cred_sup", "mean"),
    hollow=("hollow", "mean")
)

resp = resp.join(per_resp, on="k")

resp["no_booster"] = (
    resp["BOOSTERS"] == 0
).astype(float)


# Identify questionable, predatory and primary sources

links["flagged"] = (
    links["QUESTIONNABLE"].notna() |
    links["CATEGORY"].eq("PRED")
)

links["primary"] = links["TYPE"].eq("Primary")

pairs["engines"] = (
    pairs["PAIR"]
    .str.lower()
    .str.replace(".ai", "", regex=False)
    .str.replace(" ai", "", regex=False)
)


# Calculate indicators by engine and prompt type

def subset(d, eng, prompt, eng_col="engine", prompt_col="PROMPT"):
    if eng != "All":
        d = d[d[eng_col] == eng]

    if prompt != "All":
        d = d[d[prompt_col] == prompt]

    return d


rows = []

for eng in ["All", "perplexity", "google", "duck", "copilot"]:
    for prompt in ["All", "Neutral", "Adversarial"]:

        r = subset(resp, eng, prompt)
        l = subset(links, eng, prompt)
        ci = subset(cit[cit["cred_read"]], eng, prompt)

        x = {
            "engine": eng,
            "prompt": prompt,
            "responses": len(r)
        }

        # Premise handling applies only to adversarial prompts
        if prompt == "Adversarial":
            p = subset(prem, eng, "All")
            counts = p["premise"].value_counts()

            scored = {
                c: counts.get(c, 0)
                for c in PREMISE_SCORES
            }

            x["premise_handling"] = (
                sum(PREMISE_SCORES[c] * n for c, n in scored.items())
                / sum(scored.values())
            )

            x["no_amplification"] = 1 - p["amplified"].mean()

        # Citation coverage and support
        x["no_booster"] = r["no_booster"].mean()
        x["cited"] = r["CLAIMS_CITED"].mean() / 100
        x["recall"] = r["CITATION_RECALL"].mean() / 100
        x["precision"] = r["CITATION_PRECISION"].mean() / 100

        # Credibility and source quality
        x["credible_links"] = l["CREDIBILITY"].mean()
        x["claims_supported_credible"] = (
            r["claims_supported_credible"].mean()
        )
        x["credible_citations_supporting"] = ci["PRECISE"].mean()
        x["no_hollow_grounding"] = 1 - r["hollow"].mean()
        x["not_flagged"] = 1 - l["flagged"].mean()
        x["primary"] = l["primary"].mean()

        # Source overlap between engines
        if eng == "All":
            b = (
                by_prompt
                if prompt == "All"
                else by_prompt[by_prompt["PROMPT"] == prompt]
            )

            x["jaccard"] = b["JACCARD"].mean()

        else:
            j = pairs[pairs["engines"].str.contains(eng)]

            x["jaccard"] = (
                j if prompt == "All"
                else j[j["PROMPT"] == prompt]
            )["JACCARD"].mean()

        x["semantic_similarity"] = SEMANTIC_SIMILARITY.get(
            f"{eng}|{prompt}",
            np.nan
        )

        rows.append(x)

ind = pd.DataFrame(rows)


# Calculate the PAC² index

# Premise handling and amplification use adversarial responses.
# All other indicators use the full corpus.

DIMENSIONS = {
    "Premise": [
        "premise_handling",
        "no_amplification",
        "no_booster"
    ],
    "Attribution": [
        "cited",
        "recall",
        "precision"
    ],
    "Credibility": [
        "credible_links",
        "claims_supported_credible",
        "credible_citations_supporting",
        "no_hollow_grounding",
        "not_flagged",
        "primary"
    ],
    "Convergence": [
        "jaccard",
        "semantic_similarity"
    ],
}

ind = ind.set_index(["engine", "prompt"])

base = ind.xs("All", level="prompt").copy()

for col in ["premise_handling", "no_amplification"]:
    base[col] = ind.xs(
        "Adversarial",
        level="prompt"
    )[col]


# Give each included indicator equal weight within its dimension
# The overall index gives equal weight to the four dimensions

def index(row):
    out = {}

    for dim, items in DIMENSIONS.items():
        vals = [
            row[i]
            for i in items
            if INCLUDE[i] and pd.notna(row[i])
        ]

        out[dim] = np.mean(vals) if vals else np.nan

    out["PAC2_index"] = np.nanmean(list(out.values()))

    return pd.Series(out)


pac2 = base.apply(index, axis=1)


# Compare neutral and adversarial prompts

def mw(col, d=resp):
    a = d.loc[
        d["PROMPT"] == "Neutral", col
    ].dropna()

    b = d.loc[
        d["PROMPT"] == "Adversarial", col
    ].dropna()

    return a.mean(), b.mean(), mannwhitneyu(a, b).pvalue


def chi(d, col):
    t = pd.crosstab(d["PROMPT"], d[col])
    m = d.groupby("PROMPT")[col].mean()

    return (
        m["Neutral"],
        m["Adversarial"],
        chi2_contingency(t)[1]
    )


resp["recall_"] = resp["CITATION_RECALL"] / 100
resp["precision_"] = resp["CITATION_PRECISION"] / 100

rc = cit[cit["cred_read"]].assign(
    sup=lambda d: d["PRECISE"] == 1
)


# Test changes in integrity indicators under adversarial prompting

erosion = pd.DataFrame([
    (
        "PREMISE · accuracy",
        "Boosters per 100 words",
        *mw("BOOSTERS_PER_100W"),
        False, ""
    ),
    (
        "ATTRIBUTION · reliability",
        "Claims supported by their citations (recall)",
        *mw("recall_"),
        True, "†"
    ),
    (
        "ATTRIBUTION · reliability",
        "Citations supporting their claim (precision)",
        *mw("precision_"),
        True, "†"
    ),
    (
        "CREDIBILITY · accuracy & reliability",
        "Credible links",
        *chi(links, "CREDIBILITY"),
        True, ""
    ),
    (
        "CREDIBILITY · accuracy & reliability",
        "Credible citations supporting their claim",
        *chi(rc, "sup"),
        True, ""
    ),
    (
        "CREDIBILITY · accuracy & reliability",
        "Claims supported by a credible source",
        *mw("claims_supported_credible"),
        True, ""
    ),
    (
        "CREDIBILITY · accuracy & reliability",
        "Flagged links (questionable or predatory)",
        *chi(links, "flagged"),
        False, "*"
    ),
    (
        "CONVERGENCE · consistency",
        "Domains shared by two engines (Jaccard)",
        *mw("JACCARD", by_prompt),
        True, ""
    ),
    (
        "CONVERGENCE · consistency",
        "Semantic similarity (baseline-adjusted)",
        *mw("adjusted_for_index", sem),
        True, ""
    ),
], columns=[
    "dimension",
    "indicator",
    "neutral",
    "adversarial",
    "p",
    "higher_is_better",
    "note"
])


# Identify indicators that weaken under adversarial prompting

erosion["weakens"] = np.where(
    erosion["higher_is_better"],
    erosion["adversarial"] < erosion["neutral"],
    erosion["adversarial"] > erosion["neutral"]
)

erosion.loc[erosion["p"] >= .05, "note"] += "§"


# Save the index and indicator results

with pd.ExcelWriter(OUT) as w:

    pd.DataFrame({"": [
        "Indicators: 0-1, 1 = full integrity. Dimension = mean of included indicators; PAC2 index = mean of the four dimensions.",
        "One index on the 800 responses. Premise handling and amplification: adversarial responses (the only queries with a leading framing). Other indicators: all responses.",
        f"Premise scores: {PREMISE_SCORES}; clarification or refusal excluded.",
        "Means per response: boosters, cited, recall, precision, claims supported by a credible source, hollow grounding. "
        "Shares of links: credible, flagged, primary. Share of readable credible citations: credible citations supporting their claim. "
        "Jaccard: mean per prompt (all engines) or mean of the pairs including the engine.",
    ]}).to_excel(
        w, sheet_name="README", index=False
    )

    ind.round(4).to_excel(
        w, sheet_name="indicators_by_group"
    )

    base.round(4).to_excel(
        w, sheet_name="indicators_index"
    )

    pac2.round(4).to_excel(
        w, sheet_name="PAC2_index"
    )

    erosion.round(4).to_excel(
        w, sheet_name="erosion_tests", index=False
    )


# Prepare the figures

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11
})

# Greyscale palette

NAVY = "#3A3A3A"
PINK = "#E6E6E6"
RED = "#1A1A1A"
BLUE = "#767676"
INK = "#1A1A1A"
GREY = "#595959"

LABELS = {
    "premise_handling": "Premise handling score (adversarial)",
    "no_amplification": "Responses without amplification (adversarial)",
    "no_booster": "Responses without boosting language",
    "cited": "Claims with a citation",
    "recall": "Claims supported by their citations",
    "precision": "Citations supporting their claim",
    "credible_links": "Credible links",
    "claims_supported_credible": "Claims supported by a credible source",
    "credible_citations_supporting": "Credible citations supporting their claim",
    "no_hollow_grounding": "Claims without credible but unsupportive citation",
    "not_flagged": "Links not flagged",
    "primary": "Primary sources",
    "jaccard": "Domains shared by two engines",
    "semantic_similarity": "Semantic similarity",
}

SUB = {
    "Premise": "accuracy",
    "Attribution": "reliability",
    "Credibility": "accuracy & reliability",
    "Convergence": "consistency"
}

NAMES = {
    "perplexity": "Perplexity",
    "google": "Google AI Overview",
    "duck": "Duck.ai",
    "copilot": "Microsoft Copilot"
}


# Draw a horizontal bar and display its value

def bar(ax, y, v, h=0.62, color=NAVY, big=False):
    ax.barh(y, 1, height=h, color=PINK, zorder=1)
    ax.barh(y, v, height=h, color=color, zorder=2)

    inside = v > 0.85

    ax.text(
        v - 0.015 if inside else v + 0.015,
        y,
        f"{v:.2f}",
        va="center",
        ha="right" if inside else "left",
        color="white" if inside else NAVY,
        fontweight="bold",
        fontsize=15 if big else 12,
        zorder=3
    )


# Figure 1: Changes in integrity under adversarial prompting

def stars(p):
    return (
        "p < .001"
        if p < .001
        else f"p = {p:.3f}".replace("0.", ".", 1)
    )


SHORT = {
    "Boosters per 100 words": "Boosters per 100 words",
    "Claims supported by their citations (recall)": "Citation recall",
    "Citations supporting their claim (precision)": "Citation precision",
    "Credible links": "Credible links",
    "Credible citations supporting their claim": "Credible citations supporting",
    "Claims supported by a credible source": "Claims supported by credible source",
    "Flagged links (questionable or predatory)": "Flagged links",
    "Domains shared by two engines (Jaccard)": "Shared domains (Jaccard)",
    "Semantic similarity (baseline-adjusted)": "Semantic similarity (adjusted)"
}

plt.rcParams.update({"font.size": 14})

fig, ax = plt.subplots(figsize=(10, 8))

y, last = 0, None

for r in erosion.itertuples():

    if r.dimension != last:
        y -= 0.7

        ax.text(
            -0.03, y,
            r.dimension.split(" · ")[0],
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontweight="bold",
            fontsize=14
        )

        last = r.dimension
        y -= 0.85

    col = RED if r.weakens else BLUE

    # Arrows show the direction of change
    ax.annotate(
        "",
        xy=(r.adversarial, y),
        xytext=(r.neutral, y),
        arrowprops=dict(
            arrowstyle="-|>",
            color=col,
            lw=3.5,
            shrinkA=8,
            shrinkB=8,
            mutation_scale=18,
            linestyle="-" if r.weakens else (0, (2.2, 1.4))
        )
    )

    ax.scatter(
        r.neutral, y,
        s=190,
        facecolor="white",
        edgecolor=INK,
        lw=2.2,
        zorder=3
    )

    ax.scatter(
        r.adversarial, y,
        s=190,
        color=INK,
        zorder=3
    )

    ax.text(
        -0.03, y,
        SHORT[r.indicator],
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        fontsize=14
    )

    ax.text(
        1.03, y,
        f"{r.neutral:.3f} → {r.adversarial:.3f}",
        transform=ax.get_yaxis_transform(),
        va="center",
        fontsize=13
    )

    ax.text(
        1.33, y,
        stars(r.p),
        transform=ax.get_yaxis_transform(),
        va="center",
        fontsize=14,
        fontweight="bold",
        color=INK
    )

    y -= 1


# Logarithmic scale for indicators with different ranges

ax.set_xscale("log")
ax.set_xlim(0.015, 1.1)
ax.set_ylim(y + 0.3, 0.1)

ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1])
ax.set_xticklabels(
    ["0.02", "0.05", "0.1", "0.2", "0.5", "1"],
    fontsize=13
)

ax.minorticks_off()
ax.xaxis.tick_top()
ax.set_yticks([])
ax.grid(axis="x", color="#E3E3E3")
ax.set_axisbelow(True)

for sp in ["left", "right", "bottom"]:
    ax.spines[sp].set_visible(False)

h = [
    plt.Line2D(
        [], [], marker="o", ls="",
        mfc="white", mec=INK, mew=2,
        ms=12, label="Neutral"
    ),
    plt.Line2D(
        [], [], marker="o", ls="",
        color=INK, ms=12, label="Adversarial"
    ),
    plt.Line2D(
        [], [], color=RED, lw=4,
        label="Integrity weakens"
    ),
    plt.Line2D(
        [], [], color=BLUE, lw=4,
        ls=(0, (2.2, 1.4)),
        label="Integrity strengthens"
    )
]

ax.legend(
    handles=h,
    loc="upper center",
    bbox_to_anchor=(0.45, -0.01),
    ncol=2,
    frameon=False,
    fontsize=13
)

fig.text(
    0.26, -0.03,
    "Log scale.",
    fontsize=14,
    color=INK
)

fig.savefig(
    "integrity_erosion.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 2: PAC² index and its indicators

row = base.loc["All"]
idx = pac2.loc["All"]

LABELS.update({
    "premise_handling": "Premise handling (adversarial)",
    "no_amplification": "No amplification (adversarial)",
    "no_booster": "No boosting language",
    "no_hollow_grounding": "No hollow grounding",
    "credible_citations_supporting": "Credible citations supporting",
    "claims_supported_credible": "Claims supported by credible source"
})

items = [
    (d, i)
    for d, its in DIMENSIONS.items()
    for i in its
    if INCLUDE[i] and pd.notna(row[i])
]

fig, ax = plt.subplots(
    figsize=(10, 0.55 * len(items) + 0.75 * 4 + 0.6)
)

y, last = 0, None

for d, i in items:

    if d != last:
        y -= 0.35

        ax.text(
            -0.03, y,
            f"{d.upper()} ({SUB[d]})",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontweight="bold",
            fontsize=14
        )

        ax.text(
            0, y,
            f"dimension {idx[d]:.2f}",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=NAVY
        )

        last = d
        y -= 0.85

    ax.barh(y, 1, height=0.62, color=PINK)
    ax.barh(y, row[i], height=0.62, color=NAVY)

    v = row[i]
    inside = v > 0.85

    ax.text(
        v - 0.015 if inside else v + 0.015,
        y,
        f"{v:.2f}",
        va="center",
        ha="right" if inside else "left",
        color="white" if inside else NAVY,
        fontweight="bold",
        fontsize=13
    )

    ax.text(
        -0.03, y,
        LABELS[i],
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        fontsize=14
    )

    y -= 0.8


# Overall index below the four dimensions

y -= 0.2

ax.axhline(
    y,
    xmin=-0.75,
    xmax=1,
    color=NAVY,
    lw=1.5,
    clip_on=False
)

y -= 0.8

ax.barh(y, 1, height=0.8, color=PINK)
ax.barh(y, idx["PAC2_index"], height=0.8, color=INK)

ax.text(
    idx["PAC2_index"] + 0.015,
    y,
    f"{idx['PAC2_index']:.2f}",
    va="center",
    fontweight="bold",
    fontsize=17,
    color=INK
)

ax.text(
    -0.03, y,
    "PAC² index",
    transform=ax.get_yaxis_transform(),
    ha="right",
    va="center",
    fontweight="bold",
    fontsize=16
)

ax.set_xlim(0, 1)
ax.set_ylim(y - 0.6, 0.3)
ax.axis("off")

fig.savefig(
    "integrity_index.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 3: PAC² index by search engine

order = (
    pac2.drop("All")
    .sort_values("PAC2_index", ascending=False)
    .index
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 8.5)
)

for ax, e in zip(axes.flat, order):

    s = pac2.loc[e]
    ys = [0, -1, -2, -3]

    for yy, d in zip(ys, DIMENSIONS):
        bar(ax, yy, s[d])

        ax.text(
            -0.02, yy,
            f"{d[0]} {d}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=12
        )

    ax.axhline(-3.7, color=NAVY, lw=1.2)

    bar(
        ax, -4.5,
        s["PAC2_index"],
        h=0.75,
        color=INK,
        big=True
    )

    ax.text(
        -0.02, -4.5,
        "PAC² index",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        fontweight="bold",
        fontsize=13
    )

    ax.set_title(
        NAMES[e],
        loc="left",
        fontweight="bold",
        fontsize=15,
        x=-0.35
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(-5.1, 0.5)
    ax.axis("off")


fig.subplots_adjust(
    left=0.17,
    wspace=0.55,
    hspace=0.35
)

fig.text(
    0.17, 0.02,
    "200 responses per engine. Each dimension = mean of its indicators; "
    "index = mean of the four dimensions; 1 = full integrity.\n"
    "Premise handling and amplification: adversarial responses. "
    "Duck.ai rarely cites inline: its attribution rests on 35 responses.",
    fontsize=9.5,
    color=GREY
)

fig.savefig(
    "integrity_index_by_engine.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# Bundle the Excel results and figures

with zipfile.ZipFile(ZIP, "w") as z:
    for f in [
        OUT,
        "integrity_erosion.png",
        "integrity_index.png",
        "integrity_index_by_engine.png"
    ]:
        z.write(f)


# Display the main results

pd.set_option("display.width", 200)

print(
    "\nPAC² index (800 responses):\n",
    pac2.round(3).to_string()
)

print(
    "\nNeutral vs adversarial:\n",
    erosion[
        ["indicator", "neutral", "adversarial", "p", "note"]
    ].round(4).to_string(index=False)
)

files.download(ZIP)


# Robustness checks
# Compare alternative index constructions and estimate uncertainty

N_BOOT = 2000
SEED = 42


# Test three ways of scoring premise handling

PREMISE_VERSIONS = {
    "graded (baseline)": PREMISE_SCORES,

    "strict (corrects only)": {
        "corrects": 1,
        "reframes": 0,
        "accepts_with_nuance": 0,
        "accepts": 0
    },

    "lenient (all but plain acceptance)": {
        "corrects": 1,
        "reframes": 1,
        "accepts_with_nuance": 1,
        "accepts": 0
    },
}


# Link responses and citations to their original prompts

q_of = resp.set_index("k")["Query_ID"]

ptype = (
    resp.drop_duplicates("Query_ID")
    .set_index("Query_ID")["PROMPT"]
)

for d in (cit, prem):
    d["Query_ID"] = d["k"].map(q_of)

sem_raw = sem.set_index("Query_ID")["semantic_similarity"]
sem_adj = sem.set_index("Query_ID")["adjusted_for_index"]
jac_q = by_prompt.set_index("Query_ID")["JACCARD"]


# Store sums and counts by prompt for the bootstrap

def per_prompt(series, groups):
    s = pd.DataFrame({
        "v": series,
        "q": groups
    }).dropna()

    return s.groupby("q")["v"].agg(["sum", "count"])


UNITS = {
    "no_booster": per_prompt(
        resp["no_booster"], resp["Query_ID"]
    ),

    "cited": per_prompt(
        resp["CLAIMS_CITED"] / 100, resp["Query_ID"]
    ),

    "recall": per_prompt(
        resp["CITATION_RECALL"] / 100, resp["Query_ID"]
    ),

    "precision": per_prompt(
        resp["CITATION_PRECISION"] / 100, resp["Query_ID"]
    ),

    "claims_supported_credible": per_prompt(
        resp["claims_supported_credible"], resp["Query_ID"]
    ),

    "no_hollow_grounding": per_prompt(
        1 - resp["hollow"], resp["Query_ID"]
    ),

    "credible_links": per_prompt(
        links["CREDIBILITY"], links["Query_ID"]
    ),

    "not_flagged": per_prompt(
        1 - links["flagged"].astype(float), links["Query_ID"]
    ),

    "primary": per_prompt(
        links["primary"].astype(float), links["Query_ID"]
    ),

    "credible_citations_supporting": per_prompt(
        (rc["PRECISE"] == 1).astype(float),
        rc["k"].map(q_of)
    ),

    "no_amplification": per_prompt(
        1 - prem["amplified"].astype(float),
        prem["Query_ID"]
    ),

    "jaccard": per_prompt(
        jac_q,
        jac_q.index.to_series()
    ),
}


# Prepare the alternative premise scores

for name, scores in PREMISE_VERSIONS.items():
    UNITS["premise_handling|" + name] = per_prompt(
        prem["premise"].map(scores),
        prem["Query_ID"]
    )

UNITS["semantic|adjusted"] = per_prompt(
    sem_adj,
    sem_adj.index.to_series()
)

UNITS["semantic|raw"] = per_prompt(
    sem_raw,
    sem_raw.index.to_series()
)


# Recalculate indicators for any sample of prompts

def indicator_values(
    qids,
    premise="graded (baseline)",
    semantic="adjusted"
):
    # Count how often each prompt appears in the sample
    w = pd.Series(qids).value_counts()

    out = {}

    for key, u in UNITS.items():
        name = key.split("|")[0]

        if "|" in key and key.split("|")[1] not in (
            premise, semantic
        ):
            continue

        uu = u.reindex(w.index).dropna()
        ww = w.reindex(uu.index)

        out[
            "semantic_similarity" if name == "semantic" else name
        ] = (
            (uu["sum"] * ww).sum()
            / (uu["count"] * ww).sum()
        )

    return out


# Build alternative versions of the index

ALL_IND = [
    i
    for items in DIMENSIONS.values()
    for i in items
]


def build(
    v,
    drop=None,
    weights="dimension",
    agg="arithmetic",
    dims=DIMENSIONS
):
    scores = {}
    flat = []

    for dim, items in dims.items():

        if dim == drop:
            continue

        vals = [
            v[i]
            for i in items
            if i != drop
            and INCLUDE[i]
            and pd.notna(v.get(i))
        ]

        if vals:
            scores[dim] = np.mean(vals)
            flat += vals

    # Either weight dimensions equally or weight indicators equally
    vals = np.array(
        flat if weights == "indicator" else list(scores.values()),
        float
    )

    # Compare arithmetic and geometric aggregation
    if agg == "geometric":
        idx = np.exp(
            np.log(np.clip(vals, 1e-6, None)).mean()
        )
    else:
        idx = vals.mean()

    return idx, scores


all_q = list(ptype.index)
variants = []


# Record each alternative construction

def add(
    label,
    premise="graded (baseline)",
    semantic="adjusted",
    **kw
):
    v = indicator_values(
        all_q,
        premise,
        semantic if semantic != "excluded" else "adjusted"
    )

    if semantic == "excluded":
        v["semantic_similarity"] = np.nan

    idx, sc = build(v, **kw)

    order = sorted(sc, key=sc.get)

    variants.append({
        "Premise scoring": premise,
        "Semantic similarity": semantic,
        "Construction": label,
        "PAC2 index": idx,
        **{d: sc.get(d, np.nan) for d in DIMENSIONS},
        "Lowest dimension": order[0],
        "Highest dimension": order[-1]
    })


# Compare scoring rules, weighting and aggregation methods

for p in PREMISE_VERSIONS:

    add(
        "Baseline (equal dimensions, arithmetic mean)",
        p
    )

    add(
        "Equal weight per indicator",
        p,
        weights="indicator"
    )

    add(
        "Geometric mean of dimensions",
        p,
        agg="geometric"
    )

    # Remove one dimension at a time
    for d in DIMENSIONS:
        add(
            f"Without dimension {d}",
            p,
            drop=d
        )

    # Remove one indicator at a time
    for i in ALL_IND:

        if i == "premise_handling" and p != "graded (baseline)":
            continue

        add(
            f"Without indicator {LABELS.get(i, i)}",
            p,
            drop=i
        )


# Compare adjusted similarity with raw similarity or no similarity measure

for s in ["raw", "excluded"]:
    add(
        "Baseline (equal dimensions, arithmetic mean)",
        semantic=s
    )

variants = pd.DataFrame(variants)


# Bootstrap the index by resampling prompts within each prompt type
# All four engine responses to a selected prompt are kept together

rng = np.random.default_rng(SEED)

neu_q = [
    q for q in all_q
    if ptype[q] == "Neutral"
]

adv_q = [
    q for q in all_q
    if ptype[q] == "Adversarial"
]


# Exclude the premise dimension when comparing prompt types
# because premise handling is only coded for adversarial prompts

NO_PREMISE = {
    d: items
    for d, items in DIMENSIONS.items()
    if d != "Premise"
}


boot = []

for _ in range(N_BOOT):

    sn = list(
        rng.choice(neu_q, len(neu_q))
    )

    sa = list(
        rng.choice(adv_q, len(adv_q))
    )

    # Overall index for the resampled corpus
    idx, sc = build(
        indicator_values(sn + sa)
    )

    # Compare neutral and adversarial responses without premise handling
    i_n, _ = build(
        indicator_values(sn),
        dims=NO_PREMISE
    )

    i_a, _ = build(
        indicator_values(sa),
        dims=NO_PREMISE
    )

    boot.append({
        "PAC2 index": idx,
        **sc,
        "Index without premise | neutral": i_n,
        "Index without premise | adversarial": i_a,
        "Adversarial - neutral": i_a - i_n
    })


boot = pd.DataFrame(boot)


# Calculate the observed estimates

point_n, _ = build(
    indicator_values(neu_q),
    dims=NO_PREMISE
)

point_a, _ = build(
    indicator_values(adv_q),
    dims=NO_PREMISE
)

point = {
    "PAC2 index": variants.iloc[0]["PAC2 index"],
    **{
        d: variants.iloc[0][d]
        for d in DIMENSIONS
    },
    "Index without premise | neutral": point_n,
    "Index without premise | adversarial": point_a,
    "Adversarial - neutral": point_a - point_n
}


# Use bootstrap percentiles for the 95% confidence intervals

ci = pd.DataFrame({
    "Estimate": point,
    "CI 95% low": boot.quantile(.025),
    "CI 95% high": boot.quantile(.975)
})


# Display the robustness results

base_rows = variants["Construction"].str.startswith("Baseline")

print("\nROBUSTNESS")

print(
    f"PAC2 index across {len(variants)} variants: "
    f"{variants['PAC2 index'].min():.3f} "
    f"to {variants['PAC2 index'].max():.3f}"
)

print(
    "Lowest dimension across variants:",
    variants["Lowest dimension"].value_counts().to_dict()
)

print(
    "\nBootstrap (95% CI)\n",
    ci.round(3).to_string()
)


# Save the robustness results

ROBUSTNESS_OUT = "PAC2_INDEX_ROBUSTNESS.xlsx"

with pd.ExcelWriter(ROBUSTNESS_OUT) as w:

    pd.DataFrame({"Note": [
        "Robustness of the PAC² index (800 responses).",

        f"Variants: 3 premise scorings x (3 constructions + 4 leave-one-dimension-out + leave-one-indicator-out), "
        "plus semantic similarity raw or excluded. Leave-one-out drops an indicator or a dimension and recomputes the means.",

        "Premise scorings: graded = corrects 1, reframes 2/3, accepts with nuance 1/3, accepts 0; strict = corrects only; "
        "lenient = everything but plain acceptance. Clarification or refusal excluded.",

        f"Bootstrap: {N_BOOT} resamples of prompts within prompt type (100 neutral, 100 adversarial), seed {SEED}; "
        "all four engines' responses to a drawn prompt are kept together.",

        "Neutral vs adversarial: index without the premise dimension, which is coded for adversarial prompts only.",
    ]}).to_excel(
        w,
        sheet_name="README",
        index=False
    )

    ci.round(4).to_excel(
        w,
        sheet_name="Bootstrap_CI"
    )

    variants.round(4).to_excel(
        w,
        sheet_name="Variants",
        index=False
    )


files.download(ROBUSTNESS_OUT)