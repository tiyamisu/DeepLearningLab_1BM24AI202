"""Bounded character-level synthetic typing and spelling noise."""
import random
import string


def corrupt_word(word, rng, probability=0.12):
    if len(word) < 3 or rng.random() >= probability:
        return word
    operation = rng.choice(("delete", "insert", "substitute", "transpose"))
    index = rng.randrange(len(word))
    if operation == "delete":
        return word[:index] + word[index + 1:]
    if operation == "insert":
        return word[:index] + rng.choice(string.ascii_lowercase) + word[index:]
    if operation == "substitute":
        return word[:index] + rng.choice(string.ascii_lowercase) + word[index + 1:]
    if index == len(word) - 1:
        index -= 1
    return word[:index] + word[index + 1] + word[index] + word[index + 2:]


def corrupt_text(text, rng, probability=0.12, max_word_fraction=0.25):
    """Corrupt at most the configured fraction of eligible words; punctuation intact."""
    parts = str(text).split(" ")
    eligible = [i for i, token in enumerate(parts) if len(token) >= 3 and any(c.isalpha() for c in token)]
    if not eligible:
        return str(text)
    count = min(len(eligible), max(1, round(len(eligible) * max_word_fraction)))
    selected = set(rng.sample(eligible, count))
    return " ".join(corrupt_word(token, rng, probability) if i in selected else token
                     for i, token in enumerate(parts))
