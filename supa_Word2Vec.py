import torch
from collections import Counter
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("/Dataset/wikisent2.txt") as f:
    txt = f.read()[:1000000]

sents = txt.split(".")
ws = [w for sent in sents for w in sent.split(" ") if w != ""]

freq = Counter(ws)
vocab = len(freq)
w2i = {k:i for i,k in enumerate(freq.keys())}

pwds = [[w2i[w] for w in sent.split(" ") if w != ""] for sent in sents]

X_idx, Y_idx = [], []
sl = 3
for line in pwds:
    for i in range(len(line)-sl):
        X_idx.append(line[i:i+sl])
        Y_idx.append(line[i+sl])

X_idx = torch.tensor(X_idx, dtype=torch.long).to(dev)
Y_idx = torch.tensor(Y_idx, dtype=torch.long).to(dev)

emb_sz = 50
class E(nn.Module):
    def __init__(self, vocab_size, emb_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_size)
        self.fc = nn.Linear(emb_size, vocab_size)
    def forward(self, x):
        x = self.embed(x)
        x = x.mean(dim=1)
        return self.fc(x)
    def get(self, x_idx):
        return self.embed(x_idx)

m = E(vocab, emb_sz).to(dev)
crit = nn.CrossEntropyLoss()
opt = optim.Adam(m.parameters(), lr=0.001)

bs = 32
dl = DataLoader(TensorDataset(X_idx,Y_idx), batch_size=bs, shuffle=True)

for e in range(3):
    tl = 0
    for xb, yb in dl:
        xb, yb = xb.to(dev), yb.to(dev)
        opt.zero_grad()
        out = m(xb)
        loss = crit(out, yb)
        loss.backward()
        opt.step()
        tl += loss.item()
    print(f"Epoch {e+1}, Loss: {tl/len(dl):.4f}")

def emb(w):
    idx = torch.tensor([w2i[w]], dtype=torch.long).to(dev)
    with torch.no_grad():
        return m.get(idx).squeeze(0).cpu().numpy()

def cos(a,b):
    a,b = np.array(a), np.array(b)
    d = np.dot(a,b)
    n = np.linalg.norm(a)*np.linalg.norm(b)
    return d/n if n!=0 else 0

v1 = emb("rapper")
v2 = emb("album")
v3 = emb("catapult")

print("Sim 1:", cos(v1,v2))
print("Sim 2:", cos(v1,v3))

def predict_next(words, top_k=1):
    # words: list of 3 strings
    idxs = [w2i.get(w, None) for w in words]
    if None in idxs:
        return "Unknown word in input"
    inp = torch.tensor([idxs], dtype=torch.long).to(dev)
    with torch.no_grad():
        logits = m(inp)  # shape: (1, vocab)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_idxs = torch.topk(probs, top_k)
        top_words = [list(w2i.keys())[i] for i in top_idxs[0]]
    return top_words if top_k > 1 else top_words[0]

seq = ["man", "is", "home"]
next_word = predict_next(seq)
print("Next word prediction:", next_word)

next_3_words = predict_next(seq, top_k=3)
print("Top 3 predictions:", next_3_words)
