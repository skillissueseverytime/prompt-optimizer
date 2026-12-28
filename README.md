# Prompt Trimmer

A small model that makes long LLM prompts shorter. It reads the prompt, gives every word a score, and keeps only the most important words in their original order.

LLM APIs charge per token, so a shorter prompt costs less.

## Results so far

### 1. Does a shorter prompt still work?

Each method cut 20 meeting transcripts to about half of their tokens. Gemini 3.5 Flash-Lite then answered 3 questions per transcript (60 in total), and its answers were compared with the correct ones.

| This model compared with | Difference in answer score (out of 100) | Likely range |
|---|---|---|
| Full text, nothing removed | -5.0 | -12.5 to +3.3 |
| Removing random words | **+49.4** | +33.6 to +61.9 |
| Removing common words | **+12.5** | +1.7 to +23.3 |
| Microsoft's LLMLingua-2 | +2.2 | -6.7 to +13.3 |

About half of the tokens are gone, and the answer score drops by about 5 points. The model does better than both simple methods. The test is too small to say whether it is better or worse than LLMLingua-2.

*Answer score: the share of the correct answer's words that appear in Gemini's answer. It compares words, not meaning, and does not punish long answers. The range comes from resampling the 20 meetings 2,000 times.*

### 2. Does it choose the same words as GPT-4?

How often each method keeps the same words as GPT-4, when all of them keep the same number of words:

| Method | Match with GPT-4 |
|---|---|
| Random words | 36.1% |
| Remove common words | 63.0% |
| **This model** | **78.8%** |

Measured on 50 other transcripts that the model never saw in training.

## How it works

1. **Data:** meeting transcripts, each with a short version written by GPT-4.
2. **Labels:** a script compares the two texts in order and marks each word 1 (keep) or 0 (remove).

   | Please | do | not | close | the | library | on | Sunday |
   |---|---|---|---|---|---|---|---|
   | 0 | 0 | 1 | 1 | 0 | 1 | 0 | 1 |

3. **Model:** DistilBERT is fine-tuned to predict these labels. The version with the lowest validation loss is saved.
4. **Trimming:** the words with the highest scores are kept, up to the size you choose.
5. **Safety rule:** words that can change the meaning, such as "not", "never", "except", numbers and names, are always kept.

The model only removes words. It never adds or rewrites any.

## Files

| File | What it does |
|---|---|
| `project.ipynb` | Loads the data, trains the model and runs the tests |
| `labels.py` | Makes the keep/remove labels |
| `trimmer.py` | Shortens text with the trained model and the safety rule |

## How to run

The trained model and the data are not in this repo, so you train the model first. A free Google Colab GPU is enough.

1. Open `project.ipynb` in Google Colab and choose a T4 GPU.
2. Run the cells in order. The trained model is saved in a folder called `model`.
3. Shorten your own text:

```python
from trimmer import Trimmer, trim

model = Trimmer("model")
text = "Please do not close the library on Sunday, and tell everyone that the new fee is 20 dollars."
print(trim(text, model.scores, keep=0.5))
```

`keep=0.5` keeps about half of the words. The result can be longer if the text has many protected words.

## Limits

- It is trained and tested only on English meeting transcripts, so other kinds of prompts may work less well.
- The answer test is small: 20 transcripts and 60 questions, at one size.
- The safety rule uses a fixed word list and simple checks, so it can miss some important words.

## Next steps

- [x] Check if an LLM still answers correctly from a prompt cut in half
- [x] Compare with LLMLingua-2
- [ ] Repeat the answer test on 50 transcripts, and at 30% and 70% of the tokens
- [ ] Test the safety rule on 100 sentences
- [ ] Add a small demo app

