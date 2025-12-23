import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

# =====================
# SETUP
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

embed_size = 128
num_heads = 8
d_k = embed_size // num_heads
MAX_LEN = 30
batch_size = 32
epochs = 5
lr = 3e-4

# =====================
# DATA
# =====================
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

PAD, SOS, EOS = "<PAD>", "<SOS>", "<EOS>"
vocab = {PAD, SOS, EOS}

for row in dataset["train"]:
    t = row["text"].strip()
    if t and not t.startswith("="):
        vocab.update(t.split())

vocab = sorted(vocab)
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}

PAD_IDX = word2idx[PAD]
SOS_IDX = word2idx[SOS]
EOS_IDX = word2idx[EOS]
vocab_size = len(vocab)

pairs = []
for row in dataset["train"]:
    t = row["text"].strip()
    if t and not t.startswith("="):
        w = t.split()
        if len(w) > 1:
            x = [word2idx[i] for i in w]
            pairs.append(x)

def pad(x):
    return x[:MAX_LEN] + [PAD_IDX] * (MAX_LEN - len(x))

class WikiDataset(Dataset):
    def __init__(self, data):
        self.data = [pad(x) for x in data]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = torch.tensor(self.data[i])
        return x[:-1], x[1:]

loader = DataLoader(WikiDataset(pairs), batch_size=batch_size, shuffle=True)

# =====================
# POSITIONAL ENCODING
# =====================
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# =====================
# MULTI-HEAD ATTENTION
# =====================
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(embed_size, embed_size * 3)
        self.out = nn.Linear(embed_size, embed_size)

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, num_heads, d_k)
        Q, K, V = qkv.permute(2, 0, 3, 1, 4)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, embed_size)
        return self.out(out)

# =====================
# TRANSFORMER BLOCK
# =====================
class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.ln1 = nn.LayerNorm(embed_size)
        self.ff = nn.Sequential(
            nn.Linear(embed_size, embed_size * 4),
            nn.ReLU(),
            nn.Linear(embed_size * 4, embed_size),
        )
        self.ln2 = nn.LayerNorm(embed_size)

    def forward(self, x):
        x = self.ln1(x + self.attn(x))
        x = self.ln2(x + self.ff(x))
        return x

# =====================
# TRANSFORMER MODEL
# =====================
class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_IDX)
        self.pos = SinusoidalPositionalEncoding(embed_size, MAX_LEN)
        self.blocks = nn.Sequential(
            TransformerBlock(),
            TransformerBlock(),
            TransformerBlock(),
        )
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x = self.pos(x)
        x = self.blocks(x)
        return self.fc(x)

model = MiniGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

# =====================
# TRAINING
# =====================
for e in range(epochs):
    model.train()
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        optimizer.step()
        total += loss.item()
    print(f"epoch {e+1} loss {total/len(loader):.4f}")

# =====================
# INFERENCE
# =====================
model.eval()
while True:
    text = input(">> ").strip()
    if text == "exit":
        break

    tokens = [word2idx.get(w, PAD_IDX) for w in text.split()]
    for _ in range(MAX_LEN):
        inp = torch.tensor(pad(tokens)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inp)
        next_tok = torch.argmax(logits[0, len(tokens)-1]).item()
        if next_tok == EOS_IDX:
            break
        tokens.append(next_tok)

    print(" ".join(idx2word[t] for t in tokens))
