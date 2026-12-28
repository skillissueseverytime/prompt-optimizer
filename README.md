# Prompt Trimmer

A small model that makes long LLM prompts shorter. It reads the prompt, gives every word a score, and keeps only the most important words in their original order.

LLM APIs charge per token, so a shorter prompt costs less.

## Results so far

How often each method keeps the same words as GPT-4, when all of them keep the same number of words:

| Method | Match with GPT-4 |
|---|---|
| Random words | 36.1% |
| Remove common words | 63.0% |
| **This model** | **78.8%** |

Measured on 50 meeting transcripts that the model never saw in training.

This shows that the model chooses words like GPT-4 does. It does not yet show that an LLM still answers correctly from the shorter prompt. That test is next.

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
| `project.ipynb` | Loads the data, trains the model and scores it |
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

- It is trained only on English meeting transcripts, so other kinds of prompts may work less well.
- The safety rule uses a fixed word list and simple checks, so it can miss some important words.

## Next steps

- [ ] Test the safety rule on 100 sentences
- [ ] Check if an LLM still answers correctly at 70%, 50% and 30% of the tokens
- [ ] Compare with LLMLingua-2
- [ ] Add a small demo app

## Credits

- Method based on [LLMLingua-2](https://arxiv.org/abs/2403.12968) by Microsoft
- Data: [MeetingBank-LLMCompressed](https://huggingface.co/datasets/microsoft/MeetingBank-LLMCompressed) by Microsoft, licensed CC BY-NC-SA 4.0 (non-commercial use only)
- Base model: [DistilBERT](https://huggingface.co/distilbert/distilbert-base-cased)
