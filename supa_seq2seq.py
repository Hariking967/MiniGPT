from datasets import load_dataset
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

vocab = {PAD_TOKEN, SOS_TOKEN, EOS_TOKEN}

for row in dataset["train"]:
    line = row["text"].strip()
    if not line or line.startswith("="):
        continue
    for word in line.split():
        vocab.add(word)

vocab = sorted(list(vocab))
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}

PAD_IDX = word2idx[PAD_TOKEN]
SOS_IDX = word2idx[SOS_TOKEN]
EOS_IDX = word2idx[EOS_TOKEN]

vocab_size = len(vocab)
embed_size = 128
MAX_LEN = 30

pairs = []

for row in dataset["train"]:
    line = row["text"].strip()
    if not line or line.startswith("="):
        continue
    words = line.split()
    if len(words) < 2:
        continue
    enc = [word2idx[w] for w in words]
    dec = [SOS_IDX] + enc
    tgt = enc + [EOS_IDX]
    pairs.append((enc, dec, tgt))

def pad(seq):
    if len(seq) >= MAX_LEN:
        return seq[:MAX_LEN]
    return seq + [PAD_IDX] * (MAX_LEN - len(seq))

class WikiDataset(Dataset):
    def __init__(self, pairs):
        self.data = [
            (pad(e), pad(d), pad(t))
            for e, d, t in pairs
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        e, d, t = self.data[idx]
        return (
            torch.tensor(e),
            torch.tensor(d),
            torch.tensor(t),
        )

dataset = WikiDataset(pairs)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

class Seq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_IDX)
        self.encoder = nn.LSTM(embed_size, 256, 2, dropout=0.2, batch_first=True)
        self.decoder = nn.LSTM(embed_size, 256, 2, dropout=0.2, batch_first=True)
        self.fc = nn.Linear(256, vocab_size)

    def forward(self, enc_inp, dec_inp):
        enc_emb = self.embedding(enc_inp)
        _, (h, c) = self.encoder(enc_emb)
        dec_emb = self.embedding(dec_inp)
        out, _ = self.decoder(dec_emb, (h, c))
        logits = self.fc(out)
        return logits

model = Seq2Seq().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

epochs = 2

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for enc, dec, tgt in loader:
        enc = enc.to(device)
        dec = dec.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()
        logits = model(enc, dec)
        loss = criterion(logits.view(-1, vocab_size), tgt.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"epoch {epoch+1} loss {total_loss/len(loader):.4f}")

model.eval()

while True:
    text = input(">> ").strip()
    if text == "exit":
        break

    words = text.split()
    enc = [word2idx.get(w, PAD_IDX) for w in words]
    enc = pad(enc)
    enc = torch.tensor(enc).unsqueeze(0).to(device)

    with torch.no_grad():
        enc_emb = model.embedding(enc)
        _, (h, c) = model.encoder(enc_emb)

        dec_input = torch.tensor([[SOS_IDX]], device=device)
        result = []

        for _ in range(MAX_LEN):
            dec_emb = model.embedding(dec_input)
            out, (h, c) = model.decoder(dec_emb, (h, c))
            logits = model.fc(out[:, -1])
            next_token = torch.argmax(logits, dim=-1).item()
            if next_token == EOS_IDX:
                break
            result.append(idx2word[next_token])
            dec_input = torch.cat(
                [dec_input, torch.tensor([[next_token]], device=device)],
                dim=1
            )

    print(" ".join(result))
