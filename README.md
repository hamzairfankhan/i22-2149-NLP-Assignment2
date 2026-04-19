# i22-2149 — CS-4063 NLP Assignment 2

**Student**: i22-2149 · Section AI-A · FAST NUCES Islamabad · Spring 2026
**Course**: CS-4063 Natural Language Processing
**Assignment**: 2 — Neural NLP Pipeline (75 marks)

Three-part neural NLP pipeline built from scratch in PyTorch on a 250-article BBC Urdu corpus: distributional word embeddings, BiLSTM+CRF sequence labeling, and a Transformer encoder for topic classification. No pretrained models, no Gensim, no `nn.Transformer` / `nn.MultiheadAttention`.

## Results

| Task | Metric | Value |
|------|--------|-------|
| Part 1 — Skip-gram C3 | MRR on 20 word pairs | 0.2618 |
| Part 1 — Skip-gram C2 raw (best) | MRR on 20 word pairs | **0.3195** |
| Part 2 — POS (fine-tuned) | Test macro-F1 | **0.9256** |
| Part 2 — NER (BiLSTM+CRF) | Test overall F1 | **0.7463** |
| Part 2 — NER LOC / ORG / PER | Per-type F1 | 0.875 / 0.667 / 0.621 |
| Part 3 — Transformer | Test accuracy / macro-F1 | **0.6098** / 0.5530 |

NER ablations: A1 unidir 0.7353, A2 no-dropout 0.6970, A3 rand-emb 0.6774, A4 softmax 0.5588. CRF is the dominant lever.

## Repository layout

```
.
├── i22-2149_Assignment2_AI-A.ipynb   executed notebook (all cells have outputs)
├── report.pdf                        3-page report (TNR 12pt, 1.5 spacing)
├── README.md                         this file
├── data/
│   ├── raw.txt                       source corpus from Assignment 1
│   ├── Metadata.json                 titles / dates / URLs
│   ├── pos_train.conll / pos_test.conll
│   └── ner_train.conll / ner_test.conll
├── embeddings/
│   ├── tfidf_matrix.npy              10000 × 250
│   ├── ppmi_matrix.npy               10000 × 10000
│   ├── embeddings_w2v.npy            10000 × 100 (C3 Skip-gram)
│   └── word2idx.json
└── models/
    ├── bilstm_pos.pt                 fine-tuned POS tagger
    ├── bilstm_ner.pt                 BiLSTM+CRF NER model
    └── transformer_cls.pt            Transformer topic classifier
```

## Reproducing the results

1. Open `i22-2149_Assignment2_AI-A.ipynb` in Google Colab.
2. Upload `data/raw.txt` and `data/Metadata.json` to the Colab Files panel (or mount Drive).
3. Runtime → Change runtime type → **T4 GPU**.
4. Runtime → **Run all** (approximately 25–30 minutes end-to-end).

The notebook regenerates `cleaned.txt` from `raw.txt` using a pipeline that fixes two bugs from Assignment 1:

- **`<NUM>` preservation**: the Latin-stripping regex was eating the `<NUM>` placeholder. Fix: strip Latin first, use an ASCII control char (`\x02`) as a non-regex-matchable guard, swap to `<NUM>` after. Result: 3,974 `<NUM>` tokens preserved (was 0).
- **Lemmatizer gender rule**: `ئی → ا` produced wrong stems for words like `نئی`. Fix: `ئی → یا`.

## Noteworthy findings

**CRF is the dominant lever for NER** — removing it (A4) drops F1 by 0.19, three times more than any other ablation. Structured prediction matters because the entity-level metric punishes every invalid BIO transition as a boundary error.

**Unidirectional LSTM+CRF is surprisingly competitive** (A1 = 0.7353, only 0.01 below baseline) if given enough training time. The CRF transition matrix compensates for missing right context — but A1 needed 50 epochs vs baseline's 24. The first A1 run reported F1 = 0 because patience-4 early-stopping killed training before the model escaped the trivial all-O equilibrium. Rerunning with `patience=25, epochs=50` gave the true convergence value; both the failed and successful runs are visible in the notebook for transparency.

**Cleaning is not unconditionally beneficial for MRR**. C2 (raw) beat C3 (cleaned) 0.3195 vs 0.2618 because the raw corpus has 8% more training pairs and the evaluation pairs favour exact entity surface forms. Cleaning proved its worth downstream (Part 2 A3 ablation).

## Known limitations

- NER ceiling is set by gazetteer size (~157 entries); expanding to 500+ would push overall F1 above 0.85
- Topic labels are heuristic (title+lead keyword scoring); hand-annotated labels would fix the Transformer's Health_Society collapse (0% F1)
- 250 articles is below the scale where a Transformer reliably outperforms a well-tuned BiLSTM

## Commit history
Built incrementally as work progressed — see `git log --oneline` for the full history.
