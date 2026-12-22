# 5G Root-Cause Analysis without a GPU: 99.4% on TeleLogs with a Random Forest

When 5G download speed drops, a network engineer has to find **why**. [TeleLogs](https://huggingface.co/datasets/netop/TeleLogs) (Huawei Paris Research Center) is a public benchmark for this task: each case contains about 10 seconds of drive-test measurements plus the configuration of nearby antennas, and the model must pick the right root cause among 8 (vehicle too fast, antenna tilted too much, cell too far away, PCI interference, frequent handovers, etc.).

Large language models have been fine-tuned for this benchmark. This project asks a simple question: **do we actually need a multi-billion-parameter LLM for it?**

## Results (TeleLogs test set, 864 cases)

| Model | Size | Accuracy | Hardware |
|---|---|---|---|
| Qwen3-32B (general LLM, reasoning) | 32B | 33.77% | GPU |
| Qwen2.5-RCA-32B (Huawei, fine-tuned) | 32B | 95.86% | GPU |
| OTel-LLM-8.3B-Classification (AT&T) | 8.3B | ~99% (reported) | trained on 8 GPUs |
| **This project: 15 engineered features + Random Forest** | **~13 MB** | **99.42%** | **laptop CPU, 1 s training** |

LLM scores are the published pass@1 numbers from the [TeleLogs dataset card](https://huggingface.co/datasets/netop/TeleLogs) and the [AT&T model card](https://huggingface.co/att/OTel-LLM-8.3B-Classification).

- Accuracy over 5 random seeds: 99.07% to 99.54%.
- 5-fold cross-validation on the training set: about 99.2%.
- Training: about 1 second. Predicting all 864 test cases: 0.03 seconds.
- Only 5 errors left, all between C1 (tilt too large) and C3 (a neighbor cell offers higher throughput), plus one C4.

## How it works

Each TeleLogs question looks like text, but it is really two tables: drive-test measurements (one row per second) and antenna parameters. Every root cause is a physical condition that can be measured in these tables. So instead of asking an LLM to read 4,400 characters, the script:

1. **Parses the two tables** from the question text (`read_table`).
2. **Computes 15 features, each tied to a root cause**, mostly during the seconds where throughput falls below 600 Mbps:
   - C7: maximum vehicle speed
   - C8: average scheduled resource blocks
   - C2: distance between the serving antenna and the car (GPS)
   - C1: total downtilt, and whether the car is beyond the point where the beam center hits the ground (`height / tan(tilt)`)
   - C5: number of serving-cell changes (handovers)
   - C6: share of moments where a neighbor has the same PCI mod 30
   - C4 / C3: strong neighbors on another site vs. on the same site, power gap with the best neighbor, throughput offered by neighbors
3. **Trains a Random Forest** (500 decision trees that vote) with scikit-learn.

Everything is in one readable file: [`baseline_model.py`](baseline_model.py).

## Run it

```bash
pip install -r requirements.txt
python baseline_model.py
python -m pytest
```

The data is not included in this repository (the authors ask not to redistribute it). To get it, request access on the [TeleLogs page](https://huggingface.co/datasets/netop/TeleLogs), download `train.json` and `test.json` from the "Files and versions" tab, and put them in a `data/` folder.

`explore_data.py` prints one full question, the class balance and the question lengths, if you want to see what the data looks like first.

## Limitations

- TeleLogs is **synthetic**. Real networks are noisier, and the hand-crafted features rely on the root-cause definitions given in each question.
- AT&T only reports "about 99%", so this project matches it rather than clearly beating it.
- The randomized version of the test set used in the TeleLogs paper was not available in the downloaded files, so robustness to it is not measured yet.
- A Random Forest gives the cause, not a full explanation in plain language.

## Next step

An agent built on a small LLM that calls these feature functions as tools, then explains the root cause to the engineer in plain English or French.

## Author

Nawfal Heiloua, final-year BSc in Artificial Intelligence, Universidade da Coruña (Spain). Bilingual French / English. Interested in AI for telecom networks and open to AI roles in Ottawa.

## License

Code: MIT. The TeleLogs data belongs to its authors and is not part of this repository.
