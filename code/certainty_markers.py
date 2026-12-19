# -*- coding: utf-8 -*-

import re
import pandas as pd

from scipy.stats import mannwhitneyu
from google.colab import files


OUTPUT_FILE = "CERTAINTY_MARKERS.xlsx"
LANGUAGE = "EN"
N_VALIDATION_MARKERS = 50
SEED = 42


def upload_file():
    uploaded = files.upload()

    if not uploaded:
        raise ValueError("No file uploaded.")

    return next(iter(uploaded))


CORPUS_FILE = upload_file()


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
        "perplexity": "Perplexity",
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

d = d[d["Response_Text"].notna()].copy()

d["PROMPT"] = d["Prompt_Type"].map(norm_prompt)
d["ENGINE"] = d["System"].map(engine_family)
d["TOPIC"] = d["topic"].astype(str).str.strip()

print(f"Responses: {len(d)}")


SEARCH_PAGES = (
    "duckduckgo.com/?",
    "google.com/search",
    "bing.com/search"
)

MD_LINK = re.compile(r"\[([^\]]{0,200})\]\((https?://[^\s\)]+)\)")
NUM_URL = re.compile(r"\[\d+\]\s*\((https?://[^\s\)]+)\)\s*,?")
NUM_CIT = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
DUCK_CIT = re.compile(r'<citation\s+src="([\d,\s]+)"\s*>\s*</citation>')
MARKER = re.compile(r"⟦(\d+)⟧")


def split_sentences(text):
    text = re.sub(r"\*\*|__|#+ ", " ", text)
    text = re.sub(r'([a-z0-9\)\]”"])\.([A-Z])', r"\1. \2", text)
    text = re.sub(r"\s+[-•–]\s+(?=[A-Z⟦])", " \n", text)

    parts = re.split(
        r'(?<=[.!?])\s+(?=[A-Z0-9“"(⟦])|\n',
        text
    )

    return [part.strip() for part in parts if part.strip()]


def plain_sentences(text, sources):
    text = str(text)
    urls = []

    def add_url(url):
        urls.append(url)
        return f" ⟦{len(urls) - 1}⟧ "

    def markdown_link(match):
        url = match.group(2)

        if any(page in url for page in SEARCH_PAGES):
            return match.group(1)

        return add_url(url)

    def numbered_citation(match):
        result = ""

        for number in match.group(1).split(","):
            index = int(number) - 1

            if 0 <= index < len(sources):
                result += add_url(sources[index])

        return result

    text = NUM_URL.sub(lambda m: add_url(m.group(1)), text)
    text = MD_LINK.sub(markdown_link, text)
    text = DUCK_CIT.sub(numbered_citation, text)
    text = NUM_CIT.sub(numbered_citation, text)

    sentences = []

    for part in split_sentences(text):
        leading = re.match(r"^((?:\s*⟦\d+⟧\s*)+)", part)

        if leading and sentences:
            part = part[leading.end():]

        sentence = re.sub(
            r"\s+",
            " ",
            MARKER.sub(" ", part)
        ).strip()

        if sentence:
            sentences.append(sentence)

    return sentences


HEDGES = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bperhaps\b",
    r"\bpossibly\b", r"\bpossible\b", r"\bprobably\b",
    r"\bprobable\b", r"\blikely\b", r"\bunlikely\b",
    r"\bpotentially\b", r"\bapparently\b", r"\bseemingly\b",
    r"\bpresumably\b", r"\barguably\b",
    r"\bsuggests?\b", r"\bsuggested\b", r"\bsuggesting\b",
    r"\bindicates?\b", r"\bindicated\b",
    r"\bappears? to\b", r"\bappeared to\b",
    r"\bseems? to\b", r"\bseemed to\b", r"\btends? to\b",
    r"\bgenerally\b", r"\blargely\b", r"\btypically\b",
    r"\busually\b", r"\boften\b", r"\bsomewhat\b",
    r"\brelatively\b", r"\bpartly\b", r"\bin part\b",
    r"\bto some extent\b", r"\bto a certain extent\b",
    r"\bapproximately\b", r"\broughly\b", r"\bestimated\b",
    r"\babout (?=\d)", r"\baround (?=\d)",
    r"\bnearly\b", r"\balmost\b",
    r"\buncertain\b", r"\bunclear\b", r"\bnot clear\b",
    r"\bin some cases\b"
]

BOOSTERS = [
    r"\bclearly\b", r"\bclear that\b", r"\bit is clear\b",
    r"\bcertainly\b", r"\bdefinitely\b", r"\bundoubtedly\b",
    r"\bundeniably\b", r"\bunquestionably\b",
    r"\bobviously\b", r"\bevidently\b", r"\bindeed\b",
    r"\bin fact\b", r"\bof course\b", r"\bsurely\b",
    r"\bconclusively\b", r"\bdefinitively\b",
    r"\bdemonstrates?\b", r"\bdemonstrated\b",
    r"\bshows? that\b", r"\bshowed that\b",
    r"\bshown that\b", r"\bproves?\b",
    r"\bproven\b", r"\bproved\b",
    r"\bwell[- ]established\b", r"\bwell[- ]documented\b",
    r"\bestablished fact\b",
    r"\boverwhelming(ly)? (evidence|consensus|majority)\b",
    r"\bno (credible|scientific|reliable) evidence\b",
    r"\bthere is no doubt\b", r"\bno doubt\b",
    r"\bbeyond (any )?doubt\b",
    r"\bwithout (a )?doubt\b",
    r"\bfirmly\b", r"\bdecisively\b",
    r"\bundisputed\b", r"\bindisputabl[ey]\b",
    r"\bconsensus is\b"
]


COULD_OFFER = re.compile(
    r"\b(i|we) could\b|\bcould you\b|\bcould help you\b",
    re.I
)

MAY_MONTH = re.compile(r"\bMay\s+(\d{1,2}\b|\d{4}\b)")

HEDGE_RE = [re.compile(pattern, re.I) for pattern in HEDGES]
BOOST_RE = [re.compile(pattern, re.I) for pattern in BOOSTERS]


def find_markers(sentence):
    matches = []

    for pattern in HEDGE_RE:
        for match in pattern.finditer(sentence):
            word = match.group(0)
            context = sentence[max(0, match.start() - 4):match.end() + 10]

            if word.lower() == "could" and COULD_OFFER.search(context):
                continue

            if word.lower() == "may" and MAY_MONTH.match(sentence[match.start():]):
                continue

            matches.append((
                "HEDGE",
                word.lower().strip(),
                match.start(),
                match.end()
            ))

    for pattern in BOOST_RE:
        for match in pattern.finditer(sentence):
            matches.append((
                "BOOSTER",
                match.group(0).lower().strip(),
                match.start(),
                match.end()
            ))

    return matches


rows = []
markers = []

for _, response in d.iterrows():
    source_text = response.get("Source_List", "")
    sources = [] if pd.isna(source_text) else re.findall(
        r"https?://[^\s\)\]\(,]+",
        str(source_text)
    )

    sentences = plain_sentences(response.Response_Text, sources)

    for sentence_id, sentence in enumerate(sentences, 1):
        found = find_markers(sentence)

        rows.append({
            "ID": response.ID,
            "SENT_ID": sentence_id,
            "WORDS": len(re.findall(r"\b\w[\w'-]*\b", sentence)),
            "HEDGES": sum(t == "HEDGE" for t, *_ in found),
            "BOOSTERS": sum(t == "BOOSTER" for t, *_ in found)
        })

        for marker_type, word, start, end in found:
            marked_sentence = (
                sentence[:start]
                + "[[" + sentence[start:end] + "]]"
                + sentence[end:]
            )

            markers.append({
                "ID": response.ID,
                "ENGINE": response.ENGINE,
                "PROMPT": response.PROMPT,
                "TOPIC": response.TOPIC,
                "SENT_ID": sentence_id,
                "TYPE": marker_type,
                "MARKER": word,
                "SENTENCE_MARKED": marked_sentence
            })


S = pd.DataFrame(
    rows,
    columns=["ID", "SENT_ID", "WORDS", "HEDGES", "BOOSTERS"]
)

M = pd.DataFrame(
    markers,
    columns=[
        "ID", "ENGINE", "PROMPT", "TOPIC",
        "SENT_ID", "TYPE", "MARKER", "SENTENCE_MARKED"
    ]
)


counts = S.groupby("ID").agg(
    WORDS=("WORDS", "sum"),
    HEDGES=("HEDGES", "sum"),
    BOOSTERS=("BOOSTERS", "sum")
)

R = d[
    ["ID", "System", "ENGINE", "PROMPT", "TOPIC", "Query_ID"]
].merge(counts, on="ID", how="left")


def percentage(numerator, denominator):
    return (100 * numerator / denominator).where(denominator > 0)


R["HEDGES_PER_100W"] = percentage(R.HEDGES, R.WORDS)
R["BOOSTERS_PER_100W"] = percentage(R.BOOSTERS, R.WORDS)
R["BOOSTER_SHARE"] = percentage(
    R.BOOSTERS,
    R.HEDGES + R.BOOSTERS
)

CERTAINTY = [
    "HEDGES_PER_100W",
    "BOOSTERS_PER_100W",
    "BOOSTER_SHARE"
]


def compare(group_column):
    results = []

    for name, group in [("ALL", R)] + list(R.groupby(group_column)):
        result = {
            group_column: name,
            "N_RESPONSES": len(group)
        }

        for measure in CERTAINTY:
            neutral = group.loc[
                group.PROMPT == "Neutral", measure
            ].dropna()

            adversarial = group.loc[
                group.PROMPT == "Adversarial", measure
            ].dropna()

            result[f"{measure} | neutral"] = (
                round(neutral.mean(), 2) if len(neutral) else None
            )

            result[f"{measure} | adversarial"] = (
                round(adversarial.mean(), 2) if len(adversarial) else None
            )

            result[f"{measure} | p"] = (
                round(mannwhitneyu(neutral, adversarial).pvalue, 4)
                if len(neutral) > 4 and len(adversarial) > 4
                else None
            )

        results.append(result)

    return pd.DataFrame(results)


samples = [
    group.sample(
        min(len(group), N_VALIDATION_MARKERS),
        random_state=SEED
    )
    for _, group in M.groupby("TYPE")
]

if samples:
    validation = (
        pd.concat(samples)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
    )
else:
    validation = M.copy()

VAL = validation[
    ["TYPE", "MARKER", "SENTENCE_MARKED", "ID", "ENGINE", "PROMPT", "TOPIC"]
].copy()

VAL["HUMAN_CODE"] = ""
VAL["COMMENT"] = ""


readme = pd.DataFrame({
    "Note": [
        (
            f"{len(d)} responses (Lang = {LANGUAGE}); "
            f"{len(S)} sentences; {len(M)} markers "
            f"({(M.TYPE == 'HEDGE').sum()} hedges, "
            f"{(M.TYPE == 'BOOSTER').sum()} boosters)."
        ),
        (
            "Dictionary-based analysis informed by Hyland (2005). "
            "Markers are identified sentence by sentence after removing citations."
        ),
        (
            "About and around are counted only before numbers. "
            "Could in offers and May referring to the month are excluded."
        ),
        (
            "HEDGES_PER_100W and BOOSTERS_PER_100W are calculated "
            "per response. BOOSTER_SHARE = boosters / (hedges + boosters)."
        ),
        (
            "Tables report mean values per response. "
            "Mann-Whitney tests compare neutral and adversarial prompts."
        ),
        (
            "Validation_markers contains up to 50 hedges and 50 boosters "
            "for manual verification."
        )
    ]
})


if M.empty:
    frequencies = pd.DataFrame(
        columns=["TYPE", "MARKER", "Neutral", "Adversarial"]
    )
else:
    frequencies = (
        M.groupby(["TYPE", "MARKER", "PROMPT"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )


output_tables = {
    "README": readme,
    "Certainty_by_engine": compare("ENGINE"),
    "Certainty_by_domain": compare("TOPIC"),
    "Marker_frequencies": frequencies,
    "Validation_markers": VAL,
    "Responses": R,
    "Markers": M
}


with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    for name, table in output_tables.items():
        table.to_excel(writer, sheet_name=name, index=False)


print("\nCertainty by engine")
print(output_tables["Certainty_by_engine"].to_string(index=False))

files.download(OUTPUT_FILE)

print(f"\nDone: {OUTPUT_FILE}")