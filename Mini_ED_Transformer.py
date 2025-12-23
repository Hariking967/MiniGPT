import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

# =====================
# CONFIG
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
            ids = [word2idx[i] for i in w]
            pairs.append(ids)

def pad(x):
    return x[:MAX_LEN] + [PAD_IDX] * (MAX_LEN - len(x))

class WikiDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = pad(self.data[i])
        enc = x
        dec = [SOS_IDX] + x[:-1]
        tgt = x[1:] + [EOS_IDX]
        return (
            torch.tensor(enc),
            torch.tensor(dec),
            torch.tensor(tgt),
        )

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
        self.q = nn.Linear(embed_size, embed_size)
        self.k = nn.Linear(embed_size, embed_size)
        self.v = nn.Linear(embed_size, embed_size)
        self.out = nn.Linear(embed_size, embed_size)

    def forward(self, Q, K, V, mask=None):
        B, Tq, _ = Q.shape
        Tk = K.size(1)

        Q = self.q(Q).view(B, Tq, num_heads, d_k).transpose(1, 2)
        K = self.k(K).view(B, Tk, num_heads, d_k).transpose(1, 2)
        V = self.v(V).view(B, Tk, num_heads, d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)
        out = (attn @ V).transpose(1, 2).contiguous()
        out = out.view(B, Tq, embed_size)
        return self.out(out)

# =====================
# ENCODER BLOCK
# =====================
class EncoderBlock(nn.Module):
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
        x = self.ln1(x + self.attn(x, x, x))
        x = self.ln2(x + self.ff(x))
        return x

# =====================
# DECODER BLOCK
# =====================
class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = MultiHeadAttention()
        self.cross_attn = MultiHeadAttention()
        self.ln1 = nn.LayerNorm(embed_size)
        self.ln2 = nn.LayerNorm(embed_size)
        self.ln3 = nn.LayerNorm(embed_size)
        self.ff = nn.Sequential(
            nn.Linear(embed_size, embed_size * 4),
            nn.ReLU(),
            nn.Linear(embed_size * 4, embed_size),
        )

    def forward(self, x, enc_out, mask):
        x = self.ln1(x + self.self_attn(x, x, x, mask))
        x = self.ln2(x + self.cross_attn(x, enc_out, enc_out))
        x = self.ln3(x + self.ff(x))
        return x

# =====================
# TRANSFORMER
# =====================
class EncoderDecoderTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_IDX)
        self.pos = SinusoidalPositionalEncoding(embed_size, MAX_LEN)

        self.encoder = nn.Sequential(
            EncoderBlock(),
            EncoderBlock(),
        )

        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(),
            DecoderBlock(),
        ])

        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, enc_inp, dec_inp):
        enc = self.pos(self.embed(enc_inp))
        enc = self.encoder(enc)

        dec = self.pos(self.embed(dec_inp))

        T = dec.size(1)
        causal_mask = torch.tril(torch.ones(T, T, device=dec.device)).unsqueeze(0).unsqueeze(1)

        for block in self.decoder_blocks:
            dec = block(dec, enc, causal_mask)

        return self.fc(dec)

# =====================
# TRAINING
# =====================
model = EncoderDecoderTransformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

for e in range(epochs):
    model.train()
    total = 0
    for enc, dec, tgt in loader:
        enc, dec, tgt = enc.to(device), dec.to(device), tgt.to(device)
        optimizer.zero_grad()
        logits = model(enc, dec)
        loss = criterion(logits.view(-1, vocab_size), tgt.view(-1))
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
    enc = torch.tensor(pad(tokens)).unsqueeze(0).to(device)

    dec = torch.tensor([SOS_IDX], device=device).unsqueeze(0)

    for _ in range(MAX_LEN):
        with torch.no_grad():
            logits = model(enc, dec)
        next_tok = torch.argmax(logits[0, -1]).item()
        if next_tok == EOS_IDX:
            break
        dec = torch.cat([dec, torch.tensor([[next_tok]], device=device)], dim=1)

    print(" ".join(idx2word[t] for t in dec[0][1:].tolist()))
