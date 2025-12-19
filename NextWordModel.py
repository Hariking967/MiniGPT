import spacy
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

print("start")
class NextWordLSTM(nn.Module):
    def __init__(self, input_dim=300, hidden_dim=128, num_layers=1, output_dim=300):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        last_hidden = out[:, -1, :]
        out = self.fc(last_hidden)
        return out
nlp = spacy.load("en_core_web_lg")
with open("Dataset/wikisent2.txt", "r", encoding="utf-8") as f:
    text = f.read()
text = text[:1000000]
doc = nlp(text)
tokens = [token.text for token in doc]
vectors = [token.vector for token in doc]
print("Vector shape for first token:", vectors[0].shape)
print("loaded words...")
class WordDataset(Dataset):
    def __init__(self, vectors, seq_len):
        self.vectors = torch.tensor(vectors, dtype=torch.float32)
        self.seq_len = seq_len
    def __len__(self):
        return len(self.vectors) - self.seq_len
    def __getitem__(self, idx):
        x = self.vectors[idx : idx + self.seq_len]
        y = self.vectors[idx + self.seq_len]
        return x, y

seq_len = 10
input_dim = 300
BS = 32

dataset = WordDataset(vectors, seq_len=seq_len)
dataloader = DataLoader(dataset, batch_size=BS, shuffle=True)
print("loaded dataset...")
input_dim = 300
hidden_dim = 128
output_dim = 300
num_epochs = 5
batch_size = 32
lr = 0.001

model = NextWordLSTM(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=lr)
print("training...")
for epoch in range(num_epochs):
    print("epoch: ", epoch+1)
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        pred = model(batch_x)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
print("trained!")
torch.save(model.state_dict(), "nextword_lstm.pth")
print("Model saved successfully!")

print("testing...")

def predict_next_word(model, text_sequence):
    doc = nlp(text_sequence)
    if len(doc) != seq_len:
        print(f"Please enter exactly {seq_len} words!")
        return None

    input_vectors = torch.tensor([[token.vector for token in doc]], dtype=torch.float32)

    with torch.no_grad():
        pred_vector = model(input_vectors)
        pred_vector = pred_vector.numpy()[0]

    most_similar = nlp.vocab.vectors.most_similar(
        np.array([pred_vector], dtype="f"), n=1
    )
    word_id = most_similar[0][0][0]
    next_word = nlp.vocab.strings[word_id]
    return next_word

model.load_state_dict(torch.load("nextword_lstm.pth"))
model.eval()

while True:
    user_input = input(f"Enter {seq_len} words: ")
    next_word = predict_next_word(model, user_input)
    if next_word:
        print("Predicted next word:", next_word)