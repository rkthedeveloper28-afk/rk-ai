import json
import math
import os
import random
import re

HIDDEN_DIM = 448
EPOCHS = 700
LR = 0.08

with open("dataset.txt", "r", encoding="utf-8") as f:
    lines = [line.strip().lower() for line in f if line.strip()]

# Pair every "q: ..." line with its following "a: ..." line
pairs = []
current_q = None
for line in lines:
    if line.startswith("q:"):
        current_q = line[2:].strip()
    elif line.startswith("a:") and current_q is not None:
        pairs.append((current_q, line[2:].strip()))
        current_q = None

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

# Build vocabulary from all question words
vocab = sorted(list({w for q, _ in pairs for w in tokenize(q)}))
word_to_id = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)
num_classes = len(pairs)

random.seed(42)
W1 = [[random.uniform(-0.2, 0.2) for _ in range(HIDDEN_DIM)] for _ in range(vocab_size)]
b1 = [0.0] * HIDDEN_DIM
W2 = [[random.uniform(-0.2, 0.2) for _ in range(num_classes)] for _ in range(HIDDEN_DIM)]
b2 = [0.0] * num_classes

# Convert each question into a Bag-of-Words vector
X_data = []
for q, _ in pairs:
    vec = [0.0] * vocab_size
    for w in tokenize(q):
        if w in word_to_id:
            vec[word_to_id[w]] = 1.0
    X_data.append(vec)

for epoch in range(1, EPOCHS + 1):
    total_loss = 0.0
    for idx, x in enumerate(X_data):
        h_raw = [b1[j] + sum(x[i] * W1[i][j] for i in range(vocab_size)) for j in range(HIDDEN_DIM)]
        h = [v if v > 0.0 else 0.0 for v in h_raw]

        logits = [b2[k] + sum(h[j] * W2[j][k] for j in range(HIDDEN_DIM)) for k in range(num_classes)]
        max_l = max(logits)
        exps = [math.exp(v - max_l) for v in logits]
        sum_e = sum(exps)
        probs = [e / sum_e for e in exps]

        total_loss += -math.log(probs[idx] + 1e-9)

        d_logits = [probs[k] - (1.0 if k == idx else 0.0) for k in range(num_classes)]
        d_h = [0.0] * HIDDEN_DIM
        for j in range(HIDDEN_DIM):
            hj = h[j]
            for k in range(num_classes):
                dl = d_logits[k]
                d_h[j] += dl * W2[j][k]
                W2[j][k] -= LR * hj * dl
        for k in range(num_classes):
            b2[k] -= LR * d_logits[k]

        for j in range(HIDDEN_DIM):
            if h_raw[j] > 0.0:
                dh = d_h[j]
                b1[j] -= LR * dh
                for i in range(vocab_size):
                    if x[i] != 0.0:
                        W1[i][j] -= LR * x[i] * dh

    if epoch % 50 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {total_loss / num_classes:.4f}")

brain = {
    "mode": "word_neural_v2",
    "vocab": vocab,
    "answers": [a for _, a in pairs],
    "W1": W1,
    "b1": b1,
    "W2": W2,
    "b2": b2,
}

with open("brain_v2.json", "w", encoding="utf-8") as f:
    json.dump(brain, f)

print(f"Saved word-level brain_v2.json ({vocab_size} words, {num_classes} responses) in:", os.getcwd())