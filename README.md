# Urdu Neural NLP from Scratch

A from-scratch PyTorch pipeline for Urdu word representations, POS/NER tagging, and topic classification on 250 BBC Urdu articles.

## Results

| Task | Result |
|---|---:|
| Skip-gram word similarity | 0.3195 MRR |
| POS tagging | **0.9256 macro-F1** |
| BiLSTM-CRF NER | **0.7463 F1** |
| Transformer topic classification | 0.6098 accuracy |

## Built

- TF-IDF, PPMI, and Skip-gram without Gensim
- BiLSTM taggers with CRF decoding and ablations
- Multi-head attention and a Transformer encoder without `nn.Transformer`

## Run

Open `i22-2149_Assignment2_AI-A.ipynb` in Google Colab, select a T4 GPU, and run all cells. The notebook contains the complete pipeline and measured outputs.

The corpus is small and topic labels are heuristic, so these results are presented as an implementation study rather than a production benchmark.

