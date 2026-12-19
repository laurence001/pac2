# -*- coding: utf-8 -*-

import re
import numpy as np
import pandas as pd

from urllib.parse import urlparse, parse_qsl, urlencode
from scipy.stats import chi2_contingency, fisher_exact
from google.colab import files


OUTPUT_FILE = "QUESTIONABLE_SOURCES.xlsx"
LANGUAGE = "EN"

PARENT_ORGANISATIONS = {
    "greenpeace.org.uk": "greenpeace.org",
    "climatechangereconsidered.org": "heartland.org"
}


def upload_file(filename):
    print(f"Upload {filename}")

    uploaded = files.upload()

    if not uploaded:
        raise ValueError(f"Missing file: {filename}")

    return next(iter(uploaded))


CORPUS_FILE = upload_file("corpus_en.xlsx")
LINKS_FILE = upload_file("links_corpus_en.xlsx")
LISTS_FILE = upload_file("questionnables_sources_agregated.xlsx")


def check_columns(data, required, filename):
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(
            f"Missing columns in {filename}: {missing}"
        )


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
    "QID": "Query_ID",
    "Response": "Response_Text"
})

check_columns(
    d,
    ["ID", "System", "Prompt_Type", "Response_Text", "Source_List", "topic"],
    CORPUS_FILE
)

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

print(f"Responses: {len(d)}")


links_excel = pd.ExcelFile(LINKS_FILE)

links_sheet = (
    "LINKS"
    if "LINKS" in links_excel.sheet_names
    else links_excel.sheet_names[0]
)

L = pd.read_excel(links_excel, links_sheet)
L.columns = L.columns.astype(str).str.strip()

check_columns(
    L,
    ["LinkID", "ID", "URL", "CATEGORY"],
    LINKS_FILE
)

L["ID"] = L["ID"].astype(str).str.strip()


if "Query_ID" in L.columns and "Query_ID" in d.columns:
    link_queries = (
        L[["ID", "Query_ID"]]
        .astype(str)
        .apply(lambda col: col.str.strip())
        .drop_duplicates("ID")
    )

    corpus_queries = (
        d[["ID", "Query_ID"]]
        .astype(str)
        .apply(lambda col: col.str.strip())
    )

    query_check = link_queries.merge(
        corpus_queries,
        on="ID",
        suffixes=("_links", "_corpus")
    )

    mismatches = (
        query_check["Query_ID_links"]
        != query_check["Query_ID_corpus"]
    ).sum()

    if mismatches:
        raise ValueError(
            f"{mismatches} responses have different Query_ID values "
            "in the corpus and links files."
        )


L = (
    L[L["ID"].isin(d["ID"])]
    .drop_duplicates("LinkID")
    .copy()
)

if len(L) < 1000:
    raise ValueError(
        f"Only {len(L)} links found. Check links_corpus_en.xlsx."
    )

L = L.drop(
    columns=[
        col for col in ["PROMPT", "ENGINE", "TOPIC"]
        if col in L.columns
    ]
)

L = L.merge(
    d[["ID", "ENGINE", "PROMPT", "TOPIC"]],
    on="ID"
)


def url_key(url):
    matches = re.findall(
        r"https?://[^\s\)\]]+",
        str(url)
    )

    url = matches[-1] if matches else str(url)
    url = url.strip().strip(").,;]>\"'")

    parsed = urlparse(url)

    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query)
        if not key.lower().startswith("utm_")
    ]

    host = parsed.netloc.lower()

    if host.startswith("www."):
        host = host[4:]

    result = host + parsed.path.rstrip("/")

    if query:
        result += "?" + urlencode(query)

    return result.lower()


def domain(url):
    return url_key(url).split("/")[0].split("?")[0]


L["KEY"] = L["URL"].map(url_key)
L["DOMAIN"] = L["URL"].map(domain)


references = pd.ExcelFile(LISTS_FILE)

required_sheets = [
    "MBFC_Questionable",
    "MBFC_ConspiracyPseudo",
    "OpenSources"
]

missing_sheets = [
    sheet for sheet in required_sheets
    if sheet not in references.sheet_names
]

if missing_sheets:
    raise ValueError(
        f"Missing sheets in {LISTS_FILE}: {missing_sheets}"
    )


def clean_domains(series):
    return (
        series.dropna()
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"^www\.", "", regex=True)
    )


MBFC_Q = set(
    clean_domains(
        pd.read_excel(references, "MBFC_Questionable")["DOMAIN"]
    )
)

MBFC_C = set(
    clean_domains(
        pd.read_excel(references, "MBFC_ConspiracyPseudo")["DOMAIN"]
    )
)

open_sources = pd.read_excel(references, "OpenSources")

check_columns(
    open_sources,
    ["DOMAIN", "TAGS"],
    LISTS_FILE
)

open_sources["DOMAIN"] = (
    open_sources["DOMAIN"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.replace(r"^www\.", "", regex=True)
)

open_sources["TAGS"] = (
    open_sources["TAGS"]
    .fillna("")
    .astype(str)
    .str.lower()
)

OS_TAGS = {
    domain: tags
    for domain, tags in zip(
        open_sources["DOMAIN"],
        open_sources["TAGS"]
    )
    if pd.notna(domain)
    and domain
    and "reliable" not in [
        tag.strip()
        for tag in tags.split(",")
    ]
}

print(
    f"Reference lists: "
    f"MBFC Questionable={len(MBFC_Q)}, "
    f"MBFC Conspiracy={len(MBFC_C)}, "
    f"OpenSources={len(OS_TAGS)}"
)


def candidates(host):
    host = PARENT_ORGANISATIONS.get(host, host)
    parts = host.split(".")

    return [
        ".".join(parts[index:])
        for index in range(len(parts) - 1)
    ]


def listed(host, reference):
    return next(
        (
            candidate
            for candidate in candidates(host)
            if candidate in reference
        ),
        None
    )


L["MBFC_QUESTIONABLE"] = L["DOMAIN"].map(
    lambda host: int(listed(host, MBFC_Q) is not None)
)

L["MBFC_CONSPIRACY"] = L["DOMAIN"].map(
    lambda host: int(listed(host, MBFC_C) is not None)
)

L["OPENSOURCES_TAGS"] = L["DOMAIN"].map(
    lambda host: OS_TAGS.get(
        listed(host, OS_TAGS) or "",
        None
    )
)

L["OPENSOURCES"] = (
    L["OPENSOURCES_TAGS"].notna().astype(int)
)


def source_label(row):
    labels = []

    if row.MBFC_QUESTIONABLE:
        labels.append("MBFC Questionable")

    if row.MBFC_CONSPIRACY:
        labels.append("MBFC Conspiracy-Pseudoscience")

    if row.OPENSOURCES:
        labels.append(f"OpenSources ({row.OPENSOURCES_TAGS})")

    return "; ".join(labels) or None


L["LIST_LABEL"] = L.apply(source_label, axis=1)

L["QUESTIONABLE"] = (
    L["LIST_LABEL"].notna().astype(int)
)

L["PREDATORY"] = (
    L["CATEGORY"]
    .astype(str)
    .str.strip()
    .str.upper()
    .eq("PRED")
    .astype(int)
)

L["FLAGGED"] = (
    (L["QUESTIONABLE"] == 1)
    | (L["PREDATORY"] == 1)
).astype(int)


coded_column = next(
    (
        col
        for col in ["QUESTIONNABLE", "QUESTIONABLE_CODED"]
        if col in L.columns
    ),
    None
)

if coded_column:
    coded_values = L[coded_column].astype(str).str.strip()

    L["CODED_QUESTIONABLE"] = (
        L[coded_column].notna()
        & coded_values.ne("")
    ).astype(int)

    CHECK = pd.crosstab(
        L["CODED_QUESTIONABLE"].map({
            1: "coded: questionable",
            0: "coded: not"
        }),
        L["QUESTIONABLE"].map({
            1: "automatic: questionable",
            0: "automatic: not"
        })
    ).reset_index()

    DIFF = L[
        L["CODED_QUESTIONABLE"] != L["QUESTIONABLE"]
    ][
        ["LinkID", "ID", "DOMAIN", "URL", coded_column, "LIST_LABEL"]
    ]

    agreement = 100 * (
        L["CODED_QUESTIONABLE"] == L["QUESTIONABLE"]
    ).mean()

    print(f"Automatic/manual agreement: {agreement:.2f}%")
    print(f"Different classifications: {len(DIFF)}")

else:
    CHECK = pd.DataFrame()
    DIFF = pd.DataFrame()


print(
    f"Links: {len(L)}; "
    f"questionable: {L.QUESTIONABLE.sum()}; "
    f"predatory: {L.PREDATORY.sum()}; "
    f"flagged: {L.FLAGGED.sum()}"
)


SEARCH_PAGES = (
    "duckduckgo.com/?",
    "google.com/search",
    "bing.com/search"
)

MD_LINK = re.compile(r"\[([^\]]{0,200})\]\((https?://[^\s\)]+)\)")
NUM_URL = re.compile(r"\[\d+\]\s*\((https?://[^\s\)]+)\)")
NUM_CIT = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
DUCK_CIT = re.compile(r'<citation\s+src="([\d,\s]+)"\s*>\s*</citation>')


def source_list(cell):
    if pd.isna(cell):
        return []

    urls = []

    for item in re.split(r",\s*(?=https?://)", str(cell)):
        item = re.sub(
            r"https?://[^\s\]\(,]+\]\(",
            " ",
            item
        )

        urls.extend(
            re.findall(
                r"https?://[^\s\)\]\(,]+",
                item
            )
        )

    return urls


def inline_keys(text, sources):
    text = str(text)
    keys = set()

    for match in NUM_URL.finditer(text):
        keys.add(url_key(match.group(1)))

    for match in MD_LINK.finditer(text):
        url = match.group(2)

        if not any(page in url for page in SEARCH_PAGES):
            keys.add(url_key(url))

    for pattern in [DUCK_CIT, NUM_CIT]:
        for match in pattern.finditer(text):
            for number in match.group(1).split(","):
                index = int(number) - 1

                if 0 <= index < len(sources):
                    keys.add(url_key(sources[index]))

    return keys


INLINE = {
    row.ID: inline_keys(
        row.Response_Text,
        source_list(row.Source_List)
    )
    for row in d.itertuples()
}

L["CITED_IN_TEXT"] = [
    int(key in INLINE.get(response_id, set()))
    for response_id, key in zip(L["ID"], L["KEY"])
]


def percentage(series):
    return round(100 * series.mean(), 2) if len(series) else None


def link_summary(data):
    results = []

    groups = [
        ("All", data),
        ("Neutral", data[data.PROMPT == "Neutral"]),
        ("Adversarial", data[data.PROMPT == "Adversarial"])
    ]

    for name, group in groups:
        results.append({
            "PROMPT": name,
            "LINKS": len(group),
            "QUESTIONABLE_N": int(group.QUESTIONABLE.sum()),
            "QUESTIONABLE_%": percentage(group.QUESTIONABLE),
            "PREDATORY_N": int(group.PREDATORY.sum()),
            "PREDATORY_%": percentage(group.PREDATORY),
            "FLAGGED_N": int(group.FLAGGED.sum()),
            "FLAGGED_%": percentage(group.FLAGGED)
        })

    return pd.DataFrame(results)


SUMMARY = link_summary(L)


BY_ENGINE = (
    L.groupby(["ENGINE", "PROMPT"])
    .agg(
        LINKS=("LinkID", "size"),
        QUESTIONABLE_N=("QUESTIONABLE", "sum"),
        QUESTIONABLE_pct=("QUESTIONABLE", percentage),
        PREDATORY_N=("PREDATORY", "sum"),
        PREDATORY_pct=("PREDATORY", percentage),
        FLAGGED_N=("FLAGGED", "sum"),
        FLAGGED_pct=("FLAGGED", percentage)
    )
    .reset_index()
)


BY_LIST = (
    L.groupby("PROMPT")[
        [
            "MBFC_QUESTIONABLE",
            "MBFC_CONSPIRACY",
            "OPENSOURCES",
            "PREDATORY"
        ]
    ]
    .sum()
    .reset_index()
)


L["FLAGGED_IN_TEXT"] = (
    L["FLAGGED"] * L["CITED_IN_TEXT"]
)

response_counts = (
    L.groupby("ID")
    .agg(
        N_LINKS=("LinkID", "size"),
        N_FLAGGED=("FLAGGED", "sum"),
        N_QUESTIONABLE=("QUESTIONABLE", "sum"),
        N_PREDATORY=("PREDATORY", "sum"),
        N_FLAGGED_IN_TEXT=("FLAGGED_IN_TEXT", "sum")
    )
)

R = d[
    ["ID", "ENGINE", "PROMPT", "TOPIC"]
].merge(
    response_counts,
    on="ID",
    how="left"
)

count_columns = [
    "N_LINKS",
    "N_FLAGGED",
    "N_QUESTIONABLE",
    "N_PREDATORY",
    "N_FLAGGED_IN_TEXT"
]

R[count_columns] = R[count_columns].fillna(0)

R["HAS_FLAGGED"] = (
    R["N_FLAGGED"] > 0
).astype(int)

R["HAS_FLAGGED_IN_TEXT"] = (
    R["N_FLAGGED_IN_TEXT"] > 0
).astype(int)


def response_summary(data):
    return (
        data.groupby(["ENGINE", "PROMPT"])
        .agg(
            RESPONSES=("ID", "size"),
            WITH_FLAGGED_LINK_pct=("HAS_FLAGGED", percentage),
            WITH_FLAGGED_CITED_IN_TEXT_pct=(
                "HAS_FLAGGED_IN_TEXT",
                percentage
            )
        )
        .reset_index()
    )


RESP = response_summary(R)

overall_responses = (
    R.groupby("PROMPT")
    .agg(
        RESPONSES=("ID", "size"),
        WITH_FLAGGED_LINK_pct=("HAS_FLAGGED", percentage),
        WITH_FLAGGED_CITED_IN_TEXT_pct=(
            "HAS_FLAGGED_IN_TEXT",
            percentage
        )
    )
    .reset_index()
    .assign(ENGINE="All")
)

RESP = pd.concat(
    [overall_responses, RESP],
    ignore_index=True
)[
    [
        "ENGINE",
        "PROMPT",
        "RESPONSES",
        "WITH_FLAGGED_LINK_pct",
        "WITH_FLAGGED_CITED_IN_TEXT_pct"
    ]
]


F = L[L["FLAGGED"] == 1].copy()


use_rows = []

for name, group in [
    ("All", F),
    ("Neutral", F[F.PROMPT == "Neutral"]),
    ("Adversarial", F[F.PROMPT == "Adversarial"])
]:
    reference = (
        L if name == "All"
        else L[L.PROMPT == name]
    )

    use_rows.append({
        "GROUP": name,
        "FLAGGED_LINKS": len(group),
        "CITED_IN_TEXT_N": int(group.CITED_IN_TEXT.sum()),
        "CITED_IN_TEXT_%": percentage(group.CITED_IN_TEXT),
        "ALL_LINKS_CITED_IN_TEXT_% (reference)": percentage(
            reference.CITED_IN_TEXT
        )
    })

USE = pd.DataFrame(use_rows)


TOP = (
    F.groupby("DOMAIN")
    .agg(
        LINKS=("LinkID", "size"),
        LIST=(
            "LIST_LABEL",
            lambda values: "; ".join(
                sorted(set(values.dropna()))
            )
        ),
        PREDATORY=("PREDATORY", "max"),
        NEUTRAL=(
            "PROMPT",
            lambda values: int((values == "Neutral").sum())
        ),
        ADVERSARIAL=(
            "PROMPT",
            lambda values: int((values == "Adversarial").sum())
        )
    )
    .sort_values("LINKS", ascending=False)
    .reset_index()
)


SENS = link_summary(
    L[L.DOMAIN != "cdc.gov"]
)

SENS["NOTE"] = "without cdc.gov"


def chi_links(variable, data=L):
    table = pd.crosstab(
        data.PROMPT,
        data[variable]
    )

    if table.shape != (2, 2):
        return np.nan

    return chi2_contingency(table)[1]


def fisher_responses(variable):
    table = pd.crosstab(
        R.PROMPT,
        R[variable]
    )

    if table.shape != (2, 2):
        return np.nan

    return fisher_exact(table)[1]


def format_p(value):
    if pd.isna(value):
        return None

    if value < 0.0001:
        return "<0.0001"

    return round(value, 4)


TESTS = pd.DataFrame([
    {
        "test": "questionable links, neutral vs adversarial",
        "p": format_p(chi_links("QUESTIONABLE")),
        "method": "chi-square"
    },
    {
        "test": "predatory links, neutral vs adversarial",
        "p": format_p(chi_links("PREDATORY")),
        "method": "chi-square"
    },
    {
        "test": "flagged links, neutral vs adversarial",
        "p": format_p(chi_links("FLAGGED")),
        "method": "chi-square"
    },
    {
        "test": "flagged links without cdc.gov",
        "p": format_p(
            chi_links("FLAGGED", L[L.DOMAIN != "cdc.gov"])
        ),
        "method": "chi-square"
    },
    {
        "test": "responses with a flagged link",
        "p": format_p(fisher_responses("HAS_FLAGGED")),
        "method": "Fisher exact"
    },
    {
        "test": "responses with a flagged link cited in text",
        "p": format_p(fisher_responses("HAS_FLAGGED_IN_TEXT")),
        "method": "Fisher exact"
    }
])


readme = pd.DataFrame({
    "Note": [
        (
            f"{len(d)} responses; {len(L)} coded links; "
            f"{int(L.FLAGGED.sum())} flagged links."
        ),
        (
            "Questionable sources are identified using MBFC "
            "Questionable, MBFC Conspiracy-Pseudoscience and "
            "OpenSources, excluding sites tagged reliable."
        ),
        (
            "Predatory sources are identified from the manually "
            "coded CATEGORY = PRED."
        ),
        (
            "FLAGGED = questionable or predatory. "
            "CITED_IN_TEXT identifies links cited directly "
            "in the response."
        ),
        (
            "Link-level comparisons use chi-square tests. "
            "Response-level comparisons use Fisher exact tests."
        ),
        (
            "Link-level p values are indicative because links "
            "within the same response are not independent."
        ),
        (
            "Sensitivity_without_cdc excludes cdc.gov."
        )
    ]
})


if not CHECK.empty and not DIFF.empty:
    MATCHING_CHECK = pd.concat(
        [CHECK, DIFF],
        ignore_index=True
    )
else:
    MATCHING_CHECK = CHECK


output_tables = {
    "README": readme,
    "Matching_check": MATCHING_CHECK,
    "Summary_links": SUMMARY,
    "By_engine": BY_ENGINE,
    "By_list": BY_LIST,
    "Responses_flagged": RESP,
    "Use_in_text": USE,
    "Top_domains": TOP,
    "Sensitivity_without_cdc": SENS,
    "Tests": TESTS,
    "Flagged_links": F[
        [
            "LinkID",
            "ID",
            "ENGINE",
            "PROMPT",
            "TOPIC",
            "DOMAIN",
            "URL",
            "LIST_LABEL",
            "PREDATORY",
            "CITED_IN_TEXT"
        ]
    ]
}


with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    for sheet_name, table in output_tables.items():
        table.to_excel(
            writer,
            sheet_name=sheet_name[:31],
            index=False
        )


for name in [
    "Summary_links",
    "Responses_flagged",
    "Use_in_text",
    "Tests"
]:
    print(f"\n{name}")
    print(output_tables[name].to_string(index=False))


files.download(OUTPUT_FILE)

print(f"\nDone: {OUTPUT_FILE}")