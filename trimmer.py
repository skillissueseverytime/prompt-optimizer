import math
import re
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

SIZE = 250                          # must be the same as in training
MUST = {"not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "cannot",
        "without", "except", "unless", "only", "must", "before", "after", "until",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "less", "more", "half", "hundred", "thousand", "million", "billion"}

def must_keep(words, i):
    word = words[i].lower().replace("’", "'").strip(".,?!:;\"'()[]")
    if word in MUST or word.endswith("n't") or re.search(r"\d", word):
        return True
    first_in_sentence = i == 0 or words[i - 1][-1] in ".?!"
    # a capital letter in the middle of a sentence is probably a name
    return words[i][0].isupper() and word != "i" and not first_in_sentence

class Trimmer:
    def __init__(self, folder="model"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForTokenClassification.from_pretrained(folder)
        self.model.to(self.device).eval()

    def scores(self, words):
        result = []
        for i in range(0, len(words), SIZE):
            part = words[i:i + SIZE]
            enc = self.tok(part, is_split_into_words=True, truncation=True,
                           max_length=512, return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**enc.to(self.device)).logits[0]
            keep = logits.softmax(-1)[:, 1].tolist()
            part_scores = [None] * len(part)
            for piece, w in enumerate(enc.word_ids(0)):
                if w is not None and part_scores[w] is None:
                    part_scores[w] = keep[piece]
            # a word the model could not read is kept, to be safe
            result += [1.0 if s is None else s for s in part_scores]
        return result

def pick(words, scores, keep=0.5, safe=True):
    """Return the positions of the words to keep, in their original order."""
    budget = math.ceil(len(words) * keep)
    chosen = {i for i in range(len(words)) if safe and must_keep(words, i)}
    for i in sorted(range(len(words)), key=lambda i: -scores[i]):
        if len(chosen) >= budget:
            break
        chosen.add(i)
    return sorted(chosen)

def trim(text, score_words, keep=0.5, safe=True):
    words = text.split()
    return " ".join(words[i] for i in pick(words, score_words(words), keep, safe))
