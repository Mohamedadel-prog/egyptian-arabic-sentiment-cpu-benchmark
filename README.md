# Accuracy vs. Efficiency: Lightweight CPU-Only Models for Egyptian Arabic Sentiment Analysis

Code and results for the paper *"Accuracy vs. Efficiency: Benchmarking Lightweight CPU-Only Models for Egyptian Arabic Sentiment Analysis"* by Mohamed Adel Salah Al-Sayed (Mansoura University).

We benchmark eleven sentiment models that can be trained and served on a commodity CPU:
- sparse linear models over word and character n-grams;
- fastText, with and without subwords, plus product quantization;
- small neural networks trained from scratch (BiLSTM, CNN, tiny Transformer).

The models are evaluated on two Egyptian-dialect tweet datasets (ASTD and the Egyptian subset of ArSarcasm-v2). For each model we report macro-F1 together with model size, memory, single-thread latency and throughput.

## Key results

| Model | ASTD macro-F1 | ArSar-EGY macro-F1 (5-fold CV) | Latency / tweet (1 thread) | Model size |
|---|---|---|---|---|
| LR (char 2–5-grams) | **0.451** | 0.592 ± 0.013 | 0.50 ms | 2.7 MB |
| SVM (char 2–5-grams) | 0.443 | **0.594 ± 0.015** | 0.54 ms | 2.7 MB |
| fastText (subword) | 0.414 ± 0.002 | 0.555 ± 0.006 | 0.032 ms | 86 MB |
| fastText (word, quantized) | 0.414 ± 0.002 | — | 0.021 ms | 11.5 MB |
| CNN (from scratch) | 0.383 ± 0.014 | 0.523 ± 0.016 | 0.34 ms | 4.8 MB |

Full tables are in the paper and in `results/`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash data/get_data.sh                                # downloads ASTD and ArSarcasm-v2
```

## Reproduce
```bash
cd exp
python run_classical.py main      # sparse linear models
python run_all.py astd            # fastText + neural models on ASTD (5 seeds)
python run_all.py official        # official ArSarcasm-v2 Egyptian split
python run_all.py cv              # 5-fold CV on pooled ArSarcasm-v2 Egyptian
python run_classical.py ablation  # preprocessing ablation (ASTD / official split)
python ablation_cv.py             # preprocessing ablation (CV)
python qcheck.py                  # fastText full vs. quantized, 5 seeds
for m in NB-word LR-word SVM-word LR-char SVM-char SVM-word+char fastText-word fastText-word-q \
         fastText-subword fastText-subword-q BiLSTM CNN Transformer-tiny; do
  python bench.py $m >> ../results/bench.jsonl
done
python aggregate.py               # tables, figures and results/facts.json
```
Efficiency numbers depend on hardware. The paper used one core of an Intel Xeon CPU at 2.30 GHz.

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
