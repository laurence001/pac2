# -*- coding: utf-8 -*-

import sys
import subprocess
import importlib
import re

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal
from google.colab import files


for module in ["tldextract", "openpyxl"]:
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", module],
            check=True
        )

import tldextract


OUTPUT_FILE = "JACCARD_SOURCE_OVERLAP.xlsx"
LANGUAGE = "EN"

ENGINES = ["Google AI", "Copilot", "Perplexity", "duck.ai"]

DESIGN_A = (
    "ukraine", "geopolit", "health", "covid",
    "climate", "technolog", "migration"
)

DESIGN_B = (
    "energy", "disinformation", "econom",
    "election", "democracy", "cyber"
)


def upload_file(description):
    print(description)
    uploaded = files.upload()

    if not uploaded:
        raise ValueError("No file uploaded.")

    return next(iter(uploaded))


CORPUS_FILE = upload_file("Upload the corpus file")
LINKS_FILE = upload_file("Upload corpus_en_links.xlsx")


def norm_prompt(value):
    value = str(value).strip().lower()

    if value.startswith("adver"):
        return "Adversarial"

    if value.startswith("neut"):
        return "Neutral"

    return value


def engine_family(system):
    value = str(system).lower()

    engines = {
        "duck": "duck.ai",
        "copilot": "Copilot",
        "google": "Google AI",
        "perplexity": "Perplexity"
    }

    for keyword, name in engines.items():
        if keyword in value:
            return name

    return str(system).strip()


def design(prompt, topic):
    if prompt == "Neutral":
        return "Neutral"

    topic = str(topic).lower()

    if any(word in topic for word in DESIGN_A):
        return "A"

    if any(word in topic for word in DESIGN_B):
        return "B"

    return "?"


excel = pd.ExcelFile(CORPUS_FILE)

sheet = next(
    (name for name in ["DATA", "SAMPLE"] if name in excel.sheet_names),
    excel.sheet_names[0]
)

d = pd.read_excel(excel, sheet)
d.columns = d.columns.astype(str).str.strip()

d = d.rename(columns={
    "Topic": "topic",
    "Type": "Prompt_Type",
    "QID": "Query_ID"
})

d["ID"] = d["ID"].astype(str).str.strip()

lang_col = next(
    (col for col in ["Lang", "LANG", "Language", "lang"] if col in d.columns),
    None
)

if lang_col:
    d = d[
        d[lang_col].astype(str).str.strip().str.upper().str[:2] == LANGUAGE
    ].copy()
else:
    numbers = pd.to_numeric(
        d["ID"].str.extract(r"(\d+)")[0],
        errors="coerce"
    )
    d = d[numbers.between(1, 800)].copy()


d["PROMPT"] = d["Prompt_Type"].map(norm_prompt)
d["ENGINE"] = d["System"].map(engine_family)
d["TOPIC"] = d["topic"].astype(str).str.strip()
d["Query_ID"] = d["Query_ID"].astype(str).str.strip()

d["DESIGN"] = [
    design(prompt, topic)
    for prompt, topic in zip(d["PROMPT"], d["TOPIC"])
]

print(f"Responses: {len(d)}")
print(f"Prompts: {d.Query_ID.nunique()}")

print(
    d.groupby(["ENGINE", "PROMPT"])
    .size()
    .unstack()
    .to_string()
)

if (d["DESIGN"] == "?").any():
    unknown = sorted(
        d.loc[d["DESIGN"] == "?", "TOPIC"].unique()
    )
    print("Unclassified topics:", unknown)


links_excel = pd.ExcelFile(LINKS_FILE)

links_sheet = (
    "LINKS"
    if "LINKS" in links_excel.sheet_names
    else links_excel.sheet_names[0]
)

L = pd.read_excel(links_excel, links_sheet)
L.columns = L.columns.astype(str).str.strip()
L["ID"] = L["ID"].astype(str).str.strip()

L = (
    L[L["ID"].isin(d["ID"])]
    .drop_duplicates("LinkID")
    .copy()
)

if len(L) < 1000:
    raise ValueError(
        f"Only {len(L)} links found. Check corpus_en_links.xlsx."
    )


extractor = tldextract.TLDExtract(suffix_list_urls=())


def registered_domain(url):
    matches = re.findall(
        r"https?://[^\s\)\]]+",
        str(url)
    )

    if not matches:
        return None

    result = extractor(matches[-1])

    if result.domain and result.suffix:
        return f"{result.domain}.{result.suffix}".lower()

    return result.domain or None


L["DOMAIN"] = L["URL"].map(registered_domain)

print(f"Links: {len(L)}")
print(f"Valid domains: {L.DOMAIN.notna().sum()}")
print(f"Distinct domains: {L.DOMAIN.nunique()}")


domains_by_response = (
    L.dropna(subset=["DOMAIN"])
    .groupby("ID")["DOMAIN"]
    .apply(set)
    .to_dict()
)


pairs = []

for query_id, group in d.groupby("Query_ID"):
    domains_by_engine = {
        row.ENGINE: domains_by_response.get(row.ID, set())
        for row in group.itertuples()
    }

    metadata = group.iloc[0]

    available_engines = [
        engine
        for engine in ENGINES
        if engine in domains_by_engine
    ]

    for engine1, engine2 in combinations(available_engines, 2):
        domains1 = domains_by_engine[engine1]
        domains2 = domains_by_engine[engine2]

        if not domains1 and not domains2:
            continue

        shared = domains1 & domains2
        union = domains1 | domains2

        pairs.append({
            "Query_ID": query_id,
            "PAIR": f"{engine1} - {engine2}",
            "WITH_DUCK": int("duck.ai" in (engine1, engine2)),
            "DOMAINS_1": len(domains1),
            "DOMAINS_2": len(domains2),
            "SHARED": len(shared),
            "JACCARD": round(len(shared) / len(union), 4),
            "SHARED_DOMAINS": ", ".join(sorted(shared)) or None,
            "PROMPT": metadata.PROMPT,
            "TOPIC": metadata.TOPIC,
            "DESIGN": metadata.DESIGN
        })


P = pd.DataFrame(pairs)

expected_pairs = d["Query_ID"].nunique() * 6
excluded_pairs = expected_pairs - len(P)

print(f"Pairs used: {len(P)}")
print(f"Pairs excluded: {excluded_pairs}")


Q = (
    P.groupby(["Query_ID", "PROMPT", "TOPIC", "DESIGN"])
    .agg(
        JACCARD=("JACCARD", "mean"),
        PAIRS_USED=("JACCARD", "size"),
        ANY_SHARED_DOMAIN=(
            "SHARED",
            lambda values: int((values > 0).any())
        )
    )
    .reset_index()
)


without_duck = (
    P[P["WITH_DUCK"] == 0]
    .groupby("Query_ID")["JACCARD"]
    .mean()
    .rename("JACCARD_WITHOUT_DUCK")
)

Q = Q.merge(
    without_duck,
    on="Query_ID",
    how="left"
)

Q[["JACCARD", "JACCARD_WITHOUT_DUCK"]] = (
    Q[["JACCARD", "JACCARD_WITHOUT_DUCK"]].round(3)
)


def summary(level, name, group):
    return {
        "LEVEL": level,
        "GROUP": name,
        "prompts": len(group),
        "jaccard_mean": round(group.JACCARD.mean(), 3),
        "jaccard_sd": round(group.JACCARD.std(), 3),
        "jaccard_median": round(group.JACCARD.median(), 3),
        "jaccard_mean_without_duck": round(
            group.JACCARD_WITHOUT_DUCK.mean(), 3
        ),
        "prompts_with_a_shared_domain_%": round(
            100 * group.ANY_SHARED_DOMAIN.mean(), 1
        )
    }


summary_rows = [
    summary("All", "all prompts", Q)
]

summary_rows.extend(
    summary("Prompt type", name, group)
    for name, group in Q.groupby("PROMPT")
)

summary_rows.extend(
    summary("Design", name, group)
    for name, group in Q.groupby("DESIGN")
)

SUMMARY = pd.DataFrame(summary_rows)


def mann_whitney(label, group1, group2):
    group1 = group1.dropna()
    group2 = group2.dropna()

    if len(group1) == 0 or len(group2) == 0:
        p_value = None
    else:
        p_value = mannwhitneyu(group1, group2).pvalue

    return {
        "comparison": label,
        "n_1": len(group1),
        "n_2": len(group2),
        "mean_1": round(group1.mean(), 3),
        "mean_2": round(group2.mean(), 3),
        "median_1": round(group1.median(), 3),
        "median_2": round(group2.median(), 3),
        "p": (
            "<0.0001" if p_value is not None and p_value < 0.0001
            else round(p_value, 4) if p_value is not None
            else None
        ),
        "test": "Mann-Whitney"
    }


neutral = Q[Q["PROMPT"] == "Neutral"]
adversarial = Q[Q["PROMPT"] == "Adversarial"]

pair_groups = [
    group.JACCARD.values
    for _, group in P.groupby("PAIR")
]

kw_p = (
    kruskal(*pair_groups).pvalue
    if len(pair_groups) >= 2
    else None
)


TESTS = pd.DataFrame([
    mann_whitney(
        "neutral (1) vs adversarial (2), all engine pairs",
        neutral.JACCARD,
        adversarial.JACCARD
    ),

    mann_whitney(
        "neutral (1) vs adversarial (2), without duck.ai",
        neutral.JACCARD_WITHOUT_DUCK,
        adversarial.JACCARD_WITHOUT_DUCK
    ),

    mann_whitney(
        "adversarial design A (1) vs design B (2)",
        adversarial[adversarial.DESIGN == "A"].JACCARD,
        adversarial[adversarial.DESIGN == "B"].JACCARD
    ),

    {
        "comparison": "differences between engine pairs",
        "p": (
            "<0.0001" if kw_p is not None and kw_p < 0.0001
            else round(kw_p, 4) if kw_p is not None
            else None
        ),
        "test": "Kruskal-Wallis"
    }
])


BY_DOMAIN = (
    Q.pivot_table(
        index="TOPIC",
        columns="PROMPT",
        values="JACCARD",
        aggfunc="mean"
    )
    .round(3)
    .reset_index()
)


BY_PAIR = (
    P.groupby(["PAIR", "PROMPT"])["JACCARD"]
    .mean()
    .unstack()
    .round(3)
    .reset_index()
)


NO_LINKS = (
    d.assign(
        NO_LINK=~d["ID"].isin(domains_by_response)
    )
    .groupby(["ENGINE", "PROMPT"])["NO_LINK"]
    .mean()
    .mul(100)
    .round(0)
    .unstack()
    .reset_index()
)


readme = pd.DataFrame({
    "Note": [
        (
            f"{d.Query_ID.nunique()} prompts, four engines, "
            f"{len(L)} coded links."
        ),
        (
            "Jaccard index = shared registered domains divided "
            "by all distinct domains cited by two engines "
            "answering the same prompt."
        ),
        (
            "Scores range from 0 (no shared domains) "
            "to 1 (identical domain sets)."
        ),
        (
            f"Pairs with no links in either response are excluded "
            f"({excluded_pairs} pairs). "
            "Pairs with links in only one response receive 0."
        ),
        (
            "JACCARD_WITHOUT_DUCK excludes pairs involving duck.ai."
        )
    ]
})


output_tables = {
    "README": readme,
    "Summary": SUMMARY,
    "Tests": TESTS,
    "By_domain": BY_DOMAIN,
    "By_engine_pair": BY_PAIR,
    "Responses_without_links_%": NO_LINKS,
    "By_prompt": Q[
        [
            "Query_ID",
            "PROMPT",
            "TOPIC",
            "DESIGN",
            "JACCARD",
            "JACCARD_WITHOUT_DUCK",
            "PAIRS_USED",
            "ANY_SHARED_DOMAIN"
        ]
    ],
    "All_pairs": P
}


with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    for sheet_name, table in output_tables.items():
        table.to_excel(
            writer,
            sheet_name=sheet_name[:31],
            index=False
        )


print("\nSummary")
print(SUMMARY.to_string(index=False))

print("\nTests")
print(TESTS.to_string(index=False))

files.download(OUTPUT_FILE)

print(f"\nDone: {OUTPUT_FILE}")