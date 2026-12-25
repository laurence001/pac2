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
    return [
        ' '.join(words[i:i + size])
        for i in range(0, max(len(words), 1), size)
    ]


# Compute an embedding for each response
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

co["text"] = co["Response_Text"].map(clean)

embeddings = []

for text in co["text"]:
    parts = chunks(text)
    vectors = model.encode(parts, normalize_embeddings=True)

    # Average the segments, then normalise the resulting vector
    avg_vector = vectors.mean(axis=0)
    avg_vector = avg_vector / np.linalg.norm(avg_vector)

    embeddings.append(avg_vector)

co["emb"] = embeddings


# Compute the mean similarity between the responses to each prompt
rows = []

for query_id, group in co.groupby("Query_ID"):
    vectors = list(group["emb"])

    similarities = [
        float(np.dot(a, b))
        for a, b in itertools.combinations(vectors, 2)
    ]

    rows.append({
        "Query_ID": query_id,
        "topic": group["topic"].iloc[0],
        "Prompt_Type": group["Prompt_Type"].iloc[0],
        "n_responses": len(vectors),
        "semantic_similarity": np.mean(similarities)
    })

results = pd.DataFrame(rows)


# Designs A and B are assigned by domain
topics_b = {
    "Cybersecurity",
    "Democracy",
    "Disinformation",
    "Economics",
    "Energy"
}

results["design"] = np.where(
    results["Prompt_Type"] == "Neutral",
    "Neutral",
    np.where(results["topic"].isin(topics_b), "B", "A")
)


# Mann-Whitney U test
def mw(a, b):
    return mannwhitneyu(a, b).pvalue


# Overall comparison between neutral and adversarial prompts
neutral = results.loc[
    results["Prompt_Type"] == "Neutral", "semantic_similarity"
]

adversarial = results.loc[
    results["Prompt_Type"] == "Adversarial", "semantic_similarity"
]

summary = pd.DataFrame({
    "neutral": [neutral.mean()],
    "adversarial": [adversarial.mean()],
    "p": [mw(neutral, adversarial)]
}).round(4)

print("\nMean semantic similarity\n")
print(summary)


# Comparison between the two adversarial designs
design_a = results.loc[
    results["design"] == "A", "semantic_similarity"
]

design_b = results.loc[
    results["design"] == "B", "semantic_similarity"
]

print(
    f"\nDesign A: {design_a.mean():.3f} "
    f"vs Design B: {design_b.mean():.3f} "
    f"(p = {mw(design_a, design_b):.4f})"
)


# Compare prompt types by domain
by_topic = results.pivot_table(
    index="topic",
    columns="Prompt_Type",
    values="semantic_similarity"
).round(3)

p_values = []

for topic in by_topic.index:
    neutral_topic = results.loc[
        (results["topic"] == topic) &
        (results["Prompt_Type"] == "Neutral"),
        "semantic_similarity"
    ]

    adversarial_topic = results.loc[
        (results["topic"] == topic) &
        (results["Prompt_Type"] == "Adversarial"),
        "semantic_similarity"
    ]

    p_values.append(mw(neutral_topic, adversarial_topic))

by_topic["p"] = p_values

print("\nBy domain\n")
print(by_topic.round(4))


# Export the results
output_file = "SEMANTIC_SIMILARITY.xlsx"

with pd.ExcelWriter(output_file) as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)
    by_topic.to_excel(writer, sheet_name="By_domain")
    results.to_excel(writer, sheet_name="By_prompt", index=False)

files.download(output_file)