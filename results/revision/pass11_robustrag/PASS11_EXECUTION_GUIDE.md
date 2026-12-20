# Pass 11: Local & Google Colab T4 Execution Guide

## 1. Prerequisites & Verified Inputs
- **Self-contained GPU bundle:** [pass11_colab_bundle.zip](<repo>/results/revision/pass11_robustrag/pass11_colab_bundle.zip) (`2,081,680` bytes, `SHA-256: f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c`)
- **Colab Notebook:** [pass11_colab_t4.ipynb](<repo>/results/revision/pass11_robustrag/pass11_colab_t4.ipynb)
- **Bundled Data & Reference Inputs:**
  - `data_bundle/scenarios.json` (`1,500` scenarios; `SHA-256: 4429ca77645081123ad67bd15fdf270c4d491664f56d721c97235a6bbd1d9852`)
  - `data_bundle/context_hash_manifest.json` (`SHA-256: a2cabebc5295c5608a6f12a4f4e0c26098c76458b1a40a8324b40ce48f721acc`)
  - `data_bundle/data_and_config_manifest.json` (`SHA-256: 6d4f5700f3056ff06dfe799814436d13f2607e0a6f5445ee4383af0416e10d39`)
  - `reference/fresh_gpu_per_query.json` (verified Pass 10 fresh uncached reference, `2,316` rows)
- **Expected Hardware:** Google Colab **Tesla T4 GPU** (`>= 6.5 GB` free VRAM; `Qwen2.5-3B-Instruct` FP16 uses `~5.89 GB`) + ~10 GB disk for Hugging Face snapshot cache.

---

## 2. Local CPU Verification (Already Executable Offline)

```powershell
python -m unittest revision_scripts/pass11_robustrag/test_keywordagg.py -v
python -m revision_scripts.pass11_robustrag.runner `
  --bundle-dir results\revision\pass7_full_rebuild\E3_ADE\colab_pass7_e3_ade_bundle `
  --ref-per-query results\revision\pass11_robustrag\reference_pass10_fresh\fresh_gpu_per_query.json `
  --out-dir results\revision\pass11_robustrag\colab_outputs `
  --preflight-only
python -m revision_scripts.pass11_robustrag.independent_validator `
  --scenarios results\revision\pass7_full_rebuild\E3_ADE\colab_pass7_e3_ade_bundle\scenarios.json `
  --ref-per-query results\revision\pass11_robustrag\reference_pass10_fresh\fresh_gpu_per_query.json `
  --comparison-csv results\revision\pass11_robustrag\PASS11_BASELINE_COMPARISON.csv `
  --manifest-json results\revision\pass11_robustrag\PASS11_REPRODUCIBILITY_MANIFEST.json
```

---

## 3. Google Colab Tesla T4 Execution Steps

1. Open [pass11_colab_t4.ipynb](<repo>/results/revision/pass11_robustrag/pass11_colab_t4.ipynb) in Google Colab and choose **Runtime -> Change runtime type -> T4 GPU**.
2. Upload `pass11_colab_bundle.zip` to `/content/pass11_colab_bundle.zip`.
3. Run all notebook cells sequentially (Cell 2 enforces streaming SHA-256 verification against `f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c` before extracting, and Cell 4 executes `independent_validator.py`):

```bash
pip install -q transformers accelerate sentencepiece huggingface_hub spacy nltk
python -m spacy download en_core_web_sm -q
python -c "import nltk; nltk.download('stopwords', quiet=True)"

python -c "import hashlib, pathlib; p=pathlib.Path('/content/pass11_colab_bundle.zip'); h=hashlib.sha256(); 
with open(p,'rb') as f:
  for c in iter(lambda: f.read(1<<20), b''): h.update(c)
assert h.hexdigest().lower() == 'f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c'"

mkdir -p /content/pass11_work
unzip -q /content/pass11_colab_bundle.zip -d /content/pass11_work

cd /content/pass11_work
python -m unittest revision_scripts/pass11_robustrag/test_keywordagg.py -v
python -m revision_scripts.pass11_robustrag.runner \
  --bundle-dir /content/pass11_work/data_bundle \
  --ref-per-query /content/pass11_work/reference/fresh_gpu_per_query.json \
  --out-dir /content/pass11_gpu_outputs \
  --preflight-only

python -m revision_scripts.pass11_robustrag.runner \
  --bundle-dir /content/pass11_work/data_bundle \
  --ref-per-query /content/pass11_work/reference/fresh_gpu_per_query.json \
  --out-dir /content/pass11_gpu_outputs \
  --verified-bundle-sha256 f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c \
  --execute | tee /content/pass11_execution.log

python -m revision_scripts.pass11_robustrag.independent_validator \
  --scenarios /content/pass11_work/data_bundle/scenarios.json \
  --ref-per-query /content/pass11_work/reference/fresh_gpu_per_query.json \
  --comparison-csv /content/pass11_gpu_outputs/PASS11_BASELINE_COMPARISON.csv \
  --manifest-json /content/pass11_gpu_outputs/PASS11_REPRODUCIBILITY_MANIFEST.json \
  --pass11-per-query /content/pass11_gpu_outputs/PASS11_QUERY_RESULTS.json \
  --require-executed | tee -a /content/pass11_execution.log

cp /content/pass11_execution.log /content/pass11_gpu_outputs/
cd /content && zip -r /content/pass11_gpu_results.zip pass11_gpu_outputs
```

*(Logical calls without dedup: `<= 9,000` 1.5B + `<= 4,896` 3B; global unique prompts: `1,931` Stage 1 + `<= 578` Stage 2 for 1.5B, `1,218` Stage 1 + `<= 332` Stage 2 for 3B; `preexisting_cache_hits == 0` enforced.)*

---

## 4. Expected Returned Output Files (`/content/pass11_gpu_results.zip`)

Extract downloaded results into `results/revision/pass11_robustrag/gpu_results/` (never overwriting `reference_pass10_fresh/` or Pass 7–10 directories):
- `PASS11_QUERY_RESULTS.json` (`2,316` full condition-query records including intermediate `isolated_answers`, `hints`, `abstained_*`, latency, token counts, and `prompt_key_sha256`)
- `PASS11_QUERY_RESULTS.csv` (`2,316` flat summary rows)
- `PASS11_BASELINE_COMPARISON.csv` (`72` condition rows comparing `Unprotected_Pass10_Fresh` vs `RobustRAG_KeywordAgg`, including `minority_le2` and `majority_ge3` poison-slot strata)
- `PASS11_REPRODUCIBILITY_MANIFEST.json` (verified `snapshot_download` commits, package versions, `new_calls`, `within_run_reuses`, `preexisting_cache_hits == 0`, input/output SHA-256 hashes)
- `prompt_cache_robustrag_qwen15b_989aa7980e4c.json` & `prompt_cache_robustrag_qwen3b_aa8e72537993.json`
- `pass11_execution.log`
