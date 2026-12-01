"""Official AG News loading and reproducible stratified train/validation split."""
import random
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from .preprocessing import Vocabulary

LABELS = ["World", "Sports", "Business", "Sci/Tech"]


class NewsDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_length):
        self.texts, self.labels = texts, labels
        self.ids = [vocab.encode(t, max_length) for t in texts]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.tensor(self.ids[index], dtype=torch.long), torch.tensor(self.labels[index], dtype=torch.long)


def load_ag_news(seed=42, validation_fraction=0.1, max_vocab=50000, min_frequency=2, max_length=64):
    try:
        dataset = load_dataset("fancyzhx/ag_news")
    except Exception as exc:
        raise RuntimeError("Could not download/load the official AG News dataset. Check internet access, then retry; install the 'datasets' package if needed. No substitute dataset was used.") from exc
    train = dataset["train"]
    texts, labels = list(train["text"]), list(train["label"])
    train_idx, val_idx = train_test_split(range(len(texts)), test_size=validation_fraction,
                                           random_state=seed, stratify=labels)
    vocab = Vocabulary(max_vocab, min_frequency).fit(texts[i] for i in train_idx)
    test = dataset["test"]
    return ({"train": NewsDataset([texts[i] for i in train_idx], [labels[i] for i in train_idx], vocab, max_length),
             "validation": NewsDataset([texts[i] for i in val_idx], [labels[i] for i in val_idx], vocab, max_length),
             "test": NewsDataset(list(test["text"]), list(test["label"]), vocab, max_length)}, vocab,
            {"train_texts": [texts[i] for i in train_idx], "train_labels": [labels[i] for i in train_idx],
             "validation_texts": [texts[i] for i in val_idx], "validation_labels": [labels[i] for i in val_idx],
             "test_texts": list(test["text"]), "test_labels": list(test["label"])})

