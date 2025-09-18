import os
import json

# Path to the Cornell Movie Dialogs Corpus
corpus_dir = "data/cornell movie-dialogs corpus"
lines_path = os.path.join(corpus_dir, "movie_lines.txt")
convs_path = os.path.join(corpus_dir, "movie_conversations.txt")

# Load all lines into a dictionary: lineID -> text
lines = {}
with open(lines_path, encoding="iso-8859-1") as f:
    for line in f:
        parts = line.strip().split(" +++$+++ ")
        if len(parts) == 5:
            lines[parts[0]] = parts[4]

# Prepare prompt-response pairs from conversations
pairs = []
with open(convs_path, encoding="iso-8859-1") as f:
    for line in f:
        parts = line.strip().split(" +++$+++ ")
        if len(parts) == 4:
            utterance_ids = eval(parts[3])  # e.g., [ 'L198', 'L199', ... ]
            for i in range(len(utterance_ids) - 1):
                q = lines.get(utterance_ids[i])
                a = lines.get(utterance_ids[i+1])
                if q and a:
                    pairs.append({"prompt": q, "response": a})

# Save as JSONL for fine-tuning
out_path = "data/movie_dialog_pairs.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for pair in pairs:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

print(f"Saved {len(pairs)} prompt-response pairs to {out_path}")
