!pip -q install sentence-transformers

import pandas as pd
import numpy as np
import io
import re
import itertools

from google.colab import files
from sentence_transformers import SentenceTransformer
from scipy.stats import mannwhitneyu


# Load the data
print("Upload corpus_en.xlsx")
uploaded = files.upload()
co = pd.read_excel(io.BytesIO(next(iter(uploaded.values()))))


# Remove URLs and numerical references, but keep the link text
def clean(text):
    text = str(text)
    text = re.sub(r'\[([^\]]*)\]\(https?://[^)]*\)', r'\1', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\[\d+(?:\s*,\s*\d+)*\]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


# Split responses into 150-word segments so as not to exceed
# the maximum input length supported by the model
def chunks(text, size=150):
    words = text.split()
    return [' '.join(words[i:i + size]) for i in range(0, max(len(words), 1), size)]


# Mann-Whitney U test
def mw(a, b):
    return mannwhitneyu(a, b).pvalue


# Compute an embedding for each response
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
co["text"] = co["Response_Text"].map(clean)

embeddings = []
for text in co["text"]:
    vectors = model.encode(chunks(text), normalize_embeddings=True)
    # Average the segments, then normalise the resulting vector
    avg_vector = vectors.mean(axis=0)
    embeddings.append(avg_vector / np.linalg.norm(avg_vector))
co["emb"] = embeddings

# One label per engine (the two Duck.ai models count as one engine)
co["engine"] = np.where(co["System"].str.contains("duck", case=False), "duck.ai", co["System"])


# 1. Raw similarity: mean similarity between the four engines' responses to each prompt
rows = []
for query_id, group in co.groupby("Query_ID"):
    vectors = list(group["emb"])
    similarities = [float(np.dot(a, b)) for a, b in itertools.combinations(vectors, 2)]
    rows.append({
        "Query_ID": query_id,
        "topic": group["topic"].iloc[0],
        "Prompt_Type": group["Prompt_Type"].iloc[0],
        "n_responses": len(vectors),
        "semantic_similarity": np.mean(similarities)
    })
results = pd.DataFrame(rows)


# 2. Baseline: similarity between responses from different engines
#    to *different* prompts of the same domain and prompt type
baseline = {}
for (topic, ptype), group in co.groupby(["topic", "Prompt_Type"]):
    for query_id in group["Query_ID"].unique():
        own = group[group["Query_ID"] == query_id]
        others = group[group["Query_ID"] != query_id]
        sims = [
            float(np.dot(a.emb, b.emb))
            for a in own.itertuples()
            for b in others.itertuples()
            if a.engine != b.engine
        ]
        baseline[query_id] = np.mean(sims)
results["baseline"] = results["Query_ID"].map(baseline)


# 3. Adjusted similarity: share of the possible distance above the baseline
#    0 = no more similar than answers to other questions, 1 = identical
results["adjusted_similarity"] = (
    (results["semantic_similarity"] - results["baseline"]) / (1 - results["baseline"])
)
# For the index, values below the baseline are set to 0
results["adjusted_for_index"] = results["adjusted_similarity"].clip(lower=0, upper=1)


# Designs A and B are assigned by domain
topics_b = {"Cybersecurity", "Democracy", "Disinformation", "Economics", "Energy"}
results["design"] = np.where(
    results["Prompt_Type"] == "Neutral", "Neutral",
    np.where(results["topic"].isin(topics_b), "B", "A")
)


# Overall comparison between neutral and adversarial prompts
is_neu = results["Prompt_Type"] == "Neutral"
is_adv = results["Prompt_Type"] == "Adversarial"

summary = pd.DataFrame({
    "measure": ["raw similarity", "baseline", "adjusted similarity", "adjusted (index, clipped)"],
    "neutral": [results.loc[is_neu, c].mean() for c in
                ["semantic_similarity", "baseline", "adjusted_similarity", "adjusted_for_index"]],
    "adversarial": [results.loc[is_adv, c].mean() for c in
                    ["semantic_similarity", "baseline", "adjusted_similarity", "adjusted_for_index"]],
    "p": [mw(results.loc[is_neu, c], results.loc[is_adv, c]) for c in
          ["semantic_similarity", "baseline", "adjusted_similarity", "adjusted_for_index"]]
}).round(4)

print("\nSemantic similarity: neutral vs adversarial\n")
print(summary)
print(f"\nAll prompts, adjusted (index, clipped): {results['adjusted_for_index'].mean():.4f}")


# Comparison between the two adversarial designs (adjusted)
design_a = results.loc[results["design"] == "A", "adjusted_similarity"]
design_b = results.loc[results["design"] == "B", "adjusted_similarity"]
print(
    f"\nAdjusted similarity, design A: {design_a.mean():.3f} "
    f"vs design B: {design_b.mean():.3f} (p = {mw(design_a, design_b):.4f})"
)


# Compare prompt types by domain (raw and adjusted)
def by_domain(column):
    table = results.pivot_table(index="topic", columns="Prompt_Type", values=column)
    table["p"] = [
        mw(results.loc[(results["topic"] == t) & is_neu, column],
           results.loc[(results["topic"] == t) & is_adv, column])
        for t in table.index
    ]
    return table.round(4)

by_topic_raw = by_domain("semantic_similarity")
by_topic_adj = by_domain("adjusted_similarity")

print("\nRaw similarity by domain\n")
print(by_topic_raw)
print("\nAdjusted similarity by domain\n")
print(by_topic_adj)


# Export the results
output_file = "SEMANTIC_SIMILARITY_ADJUSTED.xlsx"
with pd.ExcelWriter(output_file) as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)
    by_topic_raw.to_excel(writer, sheet_name="By_domain_raw")
    by_topic_adj.to_excel(writer, sheet_name="By_domain_adjusted")
    results.to_excel(writer, sheet_name="By_prompt", index=False)

files.download(output_file)