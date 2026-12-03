# Accuracy vs. Efficiency: Lightweight CPU-Only Models for Egyptian Arabic Sentiment Analysis

Code and results for the paper *"Accuracy vs. Efficiency: Benchmarking Lightweight CPU-Only Models for Egyptian Arabic Sentiment Analysis"* by Mohamed Adel Salah Al-Sayed (Mansoura University).

We benchmark eleven sentiment models that can be trained and served on a commodity CPU:
- sparse linear models over word and character n-grams;
- fastText with and without subwords, plus product-quantized versions of both;
- small neural networks trained from scratch (BiLSTM, CNN, tiny Transformer).

The datasets are ASTD and the ArSarcasm-v2 subset labelled `egypt`, which the dataset documentation defines as Egypt and Sudan. For each model we report macro-F1 together with on-disk size, memory, single-thread latency and throughput.

[Read the revised preprint (v4)](paper/Egyptian_Arabic_Sentiment_Preprint_v4.pdf)

## Key results

| Model | ASTD macro-F1 (test) | ArSar-EGY macro-F1 (group 5-fold CV) | Latency / tweet (1 thread) | File size |
|---|---|---|---|---|
| LR (char 2–5-grams) | **0.451** | **0.583 ± 0.015** | 0.49 ms | 2.7 MiB |
| SVM (char 2–5-grams) | 0.443 | 0.572 ± 0.007 | 0.48 ms | 2.7 MiB |
| LR (word 1–2-grams) | 0.423 | 0.558 ± 0.016 | 0.37 ms | 5.4 MiB |
| fastText (subword) | 0.414 ± 0.002 | 0.551 ± 0.018 | 0.027 ms | 86.0 MiB |
| fastText (word, quantized) | 0.414 ± 0.002 | — | 0.020 ms | 11.5 MiB |
| CNN (from scratch) | 0.383 ± 0.014 | 0.509 ± 0.019 | 0.40 ms | 4.8 MiB |

On ASTD, LR (char) is not significantly better than SVM (char), SVM (word+char) or LR (word) after Holm correction. On the official ArSar-EGY test split, subword fastText had the highest observed macro-F1 (0.384 versus 0.351 for character LR). In the ASTD CPU benchmark, unquantized word fastText reached about 69,000 tweets/s, while the quantized version reached about 61,000 tweets/s in 11.5 MiB. The preprint and saved results give the full tables.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash data/get_data.sh                                # ASTD and ArSarcasm-v2 at the commits used in the paper
```

## Reproduce
Run from `exp/`. Each step writes JSON files to `results/`.
```bash
cd exp
python run_classical.py main      # sparse linear models (ASTD; official ArSarcasm-v2 split)
python run_all.py astd            # fastText + neural models on ASTD (5 seeds)
python run_all.py official        # official ArSarcasm-v2 `egypt` split, with test CIs
python run_all.py cv              # duplicate-aware group 5-fold CV on the pooled `egypt` subset
python run_classical.py ablation  # preprocessing ablation, ASTD
python ablation_cv.py             # preprocessing ablation, group CV
python qcheck.py                  # fastText full vs. product-quantized, 5 seeds
python quantize.py                # writes the quantized .ftz models used in the benchmark
python overlap.py                 # duplicates and ASTD / ArSarcasm-v2 overlap
python lib_memory.py              # memory added by importing each runtime library
: > ../results/bench.jsonl         # start a fresh benchmark log (the loop below appends to it)
for m in NB-word LR-word SVM-word LR-char SVM-char SVM-word+char fastText-word fastText-word-q \
         fastText-subword fastText-subword-q BiLSTM CNN Transformer-tiny; do
  python bench.py $m >> ../results/bench.jsonl     # single-thread efficiency, fresh process per model
done
python stats.py                   # Holm-corrected tests, official-test CIs, sarcasm analysis
python aggregate.py               # LaTeX tables, figures and results/facts.json
```
Notes:
- Latency is measured end to end per raw tweet: preprocessing, tokenization or vectorization, and prediction. Model loading time is not included.
- Sizes are on-disk file sizes in MiB. scikit-learn models are saved as uncompressed `joblib` files.
- Efficiency was measured with single-threaded inference (PyTorch and math libraries limited to one thread) on an Intel Xeon Processor @ 2.30 GHz (Linux VM). The process was **not** pinned to a specific core. On Linux you can pin it if you want, e.g. `taskset -c 0 python bench.py LR-char`, but the paper's numbers were measured without pinning.
- Efficiency numbers depend on the hardware. `bench.py` also runs on Windows; there, peak memory comes from `psutil` instead of `resource`.
- The significance tests in `stats.py` (two-sided paired bootstrap, Holm-corrected) are the ones reported in the paper. They are exploratory, because the reference model was chosen after seeing the test scores.

## Data
The datasets are not redistributed here. Please cite their authors:
- ASTD: Nabil, Aly and Atiya, EMNLP 2015 — https://github.com/mahmoudnabil/ASTD
- ArSarcasm-v2: Abu Farha, Zaghouani and Magdy, WANLP 2021 — https://github.com/iabufarha/ArSarcasm-v2

## Citation
```bibtex
@misc{alsayed2026egyptiansa,
  author = {Al-Sayed, Mohamed Adel Salah},
  title  = {Accuracy vs. Efficiency: Benchmarking Lightweight {CPU}-Only Models for {E}gyptian {A}rabic Sentiment Analysis},
  year   = {2026},
  howpublished = {\url{https://github.com/Mohamedadel-prog/egyptian-arabic-sentiment-cpu-benchmark}}
}
```

## License
The code is released under the MIT License (see `LICENSE`). The datasets keep their original licenses.
