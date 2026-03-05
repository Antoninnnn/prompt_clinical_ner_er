# RE Fine-Tuning Reproduction (i2b2 + BioRED)

This setup reproduces the **relation extraction fine-tuning** workflow described in the paper for:

- `emilyalsentzer/Bio_ClinicalBERT`
- `meta-llama/Llama-3.2-1B-Instruct`
- `meta-llama/Llama-3.2-3B-Instruct`

using separate runs on:

- `i2b2` RE
- `BioRED` RE

## 1) Install dependencies

```bash
pip install torch transformers datasets accelerate sentencepiece
```

## 2) Prepare RE datasets

```bash
python3 src/re_finetune_prepare.py --dataset i2b2 --project-root acm_bcb_ner_er --output-dir acm_bcb_ner_er/prepared_re
python3 src/re_finetune_prepare.py --dataset biored --project-root acm_bcb_ner_er --output-dir acm_bcb_ner_er/prepared_re
```

Outputs:

- `acm_bcb_ner_er/prepared_re/i2b2/{train,dev,test}.jsonl`
- `acm_bcb_ner_er/prepared_re/biored/{train,dev,test}.jsonl`

## 3) Train/Eval BioClinicalBERT (paper hyperparameters)

```bash
python3 src/re_finetune_bert.py \
  --data-dir acm_bcb_ner_er/prepared_re/i2b2 \
  --model-name emilyalsentzer/Bio_ClinicalBERT \
  --output-dir acm_bcb_ner_er/outputs/re_table2/i2b2_bioclinicalbert \
  --batch-size 8 --learning-rate 1e-5 --epochs 20
```

Run the same command for BioRED by switching `--data-dir` and `--output-dir`.

## 4) Train/Eval Llama-3.2-1B / 3B (paper hyperparameters)

```bash
python3 src/re_finetune_llama.py \
  --data-dir acm_bcb_ner_er/prepared_re/i2b2 \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --output-dir acm_bcb_ner_er/outputs/re_table2/i2b2_llama32_1b \
  --batch-size 8 --learning-rate 1e-5 --epochs 5 --max-length 1024
```

Repeat for:

- `meta-llama/Llama-3.2-3B-Instruct`
- BioRED (`--data-dir acm_bcb_ner_er/prepared_re/biored`)

## 5) One-shot runner

```bash
bash src/run_re_table2_reproduction.sh
```

## 6) Aggregate into a Table-2 style summary

```bash
python3 src/collect_table2_re.py \
  --results-root acm_bcb_ner_er/outputs/re_table2 \
  --output-dir acm_bcb_ner_er/outputs/re_table2_summary \
  --metric-key f1_micro
```

This writes:

- `acm_bcb_ner_er/outputs/re_table2_summary/re_table2_summary.csv`
- `acm_bcb_ner_er/outputs/re_table2_summary/re_table2_summary.md`
- `acm_bcb_ner_er/outputs/re_table2_summary/re_results_long.csv`

## Notes

- LLaMA runs are **full-parameter fine-tuning** (no LoRA) to match the paper description.
- Expected hardware for the paper setup is high-end GPU (paper reports H100).
- Final metrics are written to `outputs/.../metrics.json` with `f1_micro`, `f1_macro`, and accuracy.
