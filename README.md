# The Code of Paper
# *Perceive-and-Plan: Decomposed In-Context Learning with Saliency-Guided Perception for Clinical Skill Keyframe Reordering*

This repository is the open-source implementation of our ClinSkill QA 2026 system, built around a **decomposed in-context learning paradigm**:

- **Stage I — Perceive**: structured multimodal description with saliency-guided PiP enhancement.
- **Stage II — Plan**: temporal ordering from visual evidence and Stage I descriptions under a fresh conversation context.

The pipeline is designed for **training-free procedural reasoning**: no parameter updates, no LoRA, no task-specific fine-tuning.

Competition page: <https://www.codabench.org/competitions/14884/#/results-tab>

---

## Highlights

- **Decomposed ICL** for stable reasoning (perception and planning are explicitly separated)
- **Saliency-guided Picture-in-Picture (PiP)** to amplify clinically critical regions (head/chest)
- **OpenAI-compatible BaiLian API integration** for `qwen3.6-plus`
- **Checkpoint-friendly JSON outputs** for reproducibility and downstream evaluation

---

## Model & API

This open-source version is configured for **Alibaba Cloud BaiLian** OpenAI-compatible endpoint:

- Base URL: `https://dashscope.aliyuncs.com/compatible-mode/v1`
- Model (default): `qwen3.6-plus`
- BaiLian model page: <https://bailian.console.aliyun.com/cn-beijing/?tab=model#/model-market/detail/qwen3.6-plus>

> Security note: API keys are never hard-coded in this repository. Use environment variables only.

---

## Repository Structure

```text
.
├── run_perceive_and_plan.py   # lightweight open-source pipeline
├── way2_full_release.py       # full way2 logic (API-sanitized wrapper)
├── .env.example               # configuration template
├── requirements.txt
└── outputs/                   # generated during execution
```

---

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Configure environment

```bash
cp .env.example .env
```

Then export the values (or use your own env-loader):

```bash
export BAILIAN_API_KEY="your_key"
export BAILIAN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export MODEL_ID="qwen3.6-plus"
export DATA_DIR="/path/to/clinskill"
export INPUT_JSON="/path/to/clinskill/BLS_input.json"
export OUTPUT_JSON="./outputs/predictions_perceive_and_plan.json"
```

### 3) Run

```bash
python run_perceive_and_plan.py
```

For full way2 behavior (all original logic, API removed):

```bash
python way2_full_release.py
```

---

## Output Format

Each sample is stored as:

```json
{
  "sample_id": "xxx",
  "descriptions": "...",
  "explanation": "...",
  "sorted_order": ["A", "B", "C", "D"],
  "error": null
}
```

---

## Reproducibility Notes

- Stage I uses higher temperature for rich visual decomposition.
- Stage II uses lower temperature for deterministic temporal sequencing.
- Saliency PiP can be disabled with `ROI_ENHANCE_MODE=none`.
- For large-scale runs, tune `MAX_RETRIES`, `REQUEST_TIMEOUT`, and `DELAY_SECONDS`.

---

## Citation

If this code helps your research, please cite:

```bibtex
@inproceedings{perceive_plan_clinskill_2026,
  title={Perceive-and-Plan: Decomposed In-Context Learning with Saliency-Guided Perception for Clinical Skill Keyframe Reordering},
  author={Huang, Bin and Luo, Yi and Hua, Zhongtian and Zhao, Guanghui and Yuan, Kaixuan and Zhang, Kunli},
  year={2026}
}
```

---

## Disclaimer

This repository is intended for research on educational clinical simulation benchmarks.
It is **not** a medical diagnostic system and must not be used for real clinical decision-making.

## License

Released under the MIT License. See `LICENSE`.
