import torch
import numpy as np
import torch.optim as optim
import torch.nn as nn
from gensim.models import KeyedVectors

word2vec_output_file = r"C:\HARI\MiniGPT\glove.2024.wikigiga.100d\wiki_giga_2024_100_MFT20_vectors.word2vec.txt"

model = KeyedVectors.load_word2vec_format(word2vec_output_file, binary=False)
print(f"Loaded {len(model.index_to_key)} word vectors of dimension {model.vector_size}")

# Quick tests
print("Vector for 'computer':", model["i'm"][:10])
print("Most similar to 'king':", model.most_similar('king')[:5])

class StackedLSTMs5(nn.Module):
    def __init__(self, input_size, hidden_sizes):
        super().__init__()
        assert len(hidden_sizes) == 5, "hidden_sizes must have 5 elements"

        # Create 5 LSTM layers manually
        self.lstm1 = nn.LSTM(input_size, hidden_sizes[0], batch_first=True)
        self.lstm2 = nn.LSTM(hidden_sizes[0], hidden_sizes[1], batch_first=True)
        self.lstm3 = nn.LSTM(hidden_sizes[1], hidden_sizes[2], batch_first=True)
        self.lstm4 = nn.LSTM(hidden_sizes[2], hidden_sizes[3], batch_first=True)
        self.lstm5 = nn.LSTM(hidden_sizes[3], hidden_sizes[4], batch_first=True)

    def forward(self, x):
        outputs = []

        out1, state1 = self.lstm1(x)
        outputs.append((out1, state1))

        out2, state2 = self.lstm2(out1)
        outputs.append((out2, state2))

        out3, state3 = self.lstm3(out2)
        outputs.append((out3, state3))

        out4, state4 = self.lstm4(out3)
        outputs.append((out4, state4))

        out5, state5 = self.lstm5(out4)
        outputs.append((out5, state5))

        return outputs  # list of 5 tuples: (seq_output, (h, c))

class SeqToSeq(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = StackedLSTMs5(input_size=100, hidden_sizes=[100, 100, 100, 100, 100])
        self.block1 = StackedLSTMs5(input_size=100, hidden_sizes=[100, 100, 100, 100, 100])
        self.block1 = StackedLSTMs5(input_size=100, hidden_sizes=[100, 100, 100, 100, 100])

    def forward(self, x):
        pass