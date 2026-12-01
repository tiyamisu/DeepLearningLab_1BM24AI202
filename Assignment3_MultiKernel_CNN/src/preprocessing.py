"""Deterministic text normalization, tokenization, vocabulary and padding."""
import re
from collections import Counter

PAD, UNK = "<pad>", "<unk>"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?|[^\w\s]", re.IGNORECASE)


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def tokenize(text):
    return TOKEN_RE.findall(clean_text(text))


class Vocabulary:
    def __init__(self, max_size=50000, min_frequency=2):
        self.max_size, self.min_frequency = max_size, min_frequency
        self.itos = [PAD, UNK]
        self.stoi = {token: i for i, token in enumerate(self.itos)}

    def fit(self, texts):
        counts = Counter(token for text in texts for token in tokenize(text))
        words = [w for w, n in counts.most_common() if n >= self.min_frequency and w not in self.stoi]
        words = words[:max(0, self.max_size - len(self.itos))]
        self.itos.extend(words)
        self.stoi = {token: i for i, token in enumerate(self.itos)}
        return self

    def encode(self, text, max_length):
        ids = [self.stoi.get(token, 1) for token in tokenize(text)[:max_length]]
        return ids + [0] * (max_length - len(ids))

    def __len__(self):
        return len(self.itos)
