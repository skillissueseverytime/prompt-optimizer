from difflib import SequenceMatcher
from nltk.stem import PorterStemmer

stem = PorterStemmer().stem

def basic(word):
    return stem(word.lower().strip(".,?!:;\"'()[]-"))

def make_labels(long_text, short_text):
    words = long_text.split()
    long_basic = [basic(w) for w in words]
    short_basic = [basic(w) for w in short_text.split() if basic(w)]

    labels = [0] * len(words)              # start with "remove" for every word
    match = SequenceMatcher(None, long_basic, short_basic, autojunk=False)
    for block in match.get_matching_blocks():
        for i in range(block.a, block.a + block.size):
            labels[i] = 1                  # also in the short text: "keep"

    found = sum(labels) / max(len(short_basic), 1)
    return words, labels, found
