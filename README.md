<h1 align="center">PromptShield</h1>
<p align="center">
  <strong>ML-powered prompt injection detection and security gateway</strong><br>
  Comparative NLP experiments, transformer fine-tuning and local inference with FastAPI
</p>
<p align="center"><img src="assets/stack.svg" alt="Python · PyTorch · scikit-learn · Hugging Face Transformers · FastAPI" width="510"></p>

<p align="center">
  <strong>95.54% best validation macro F1</strong> (Linear SVM) &nbsp; · &nbsp; 3 classifiers &nbsp; · &nbsp; 4,391 training rows &nbsp; · &nbsp; 941 validation rows
</p>

![PromptShield blocking a request to override instructions and reveal the system prompt](assets/screenshots/block-result.png)

**Live DeBERTa scan** · The gateway blocked an instruction override. Its score of `0.999342` exceeded the 0.90 threshold. The scanner also flagged two matching phrases.

[Architecture](#architecture) · [Model performance](#model-performance) · [Gallery](#application-gallery) · [Research findings](#research-findings) · [Quick start](#quick-start) · [Documentation](#documentation)

## Overview

A prompt injection tries to make an AI application follow an attacker's instructions, for example by asking it to disclose hidden context. PromptShield investigates how well a classifier can screen that input before it reaches a language model.

The research prototype runs entirely on the local machine so prompts stay private and scans require no hosted API. Its biggest limitation is overblocking. The default gateway blocked **81% of ordinary prompts** in a separate benign-chat evaluation.

### Key features

- **Compare classifiers.** Train TF-IDF baselines, fine-tune DeBERTa-v3-small and compare their validation errors in the dashboard.
- **Inspect a decision.** Scan one prompt and see the classifier prediction, gateway action, matched phrases and reason codes together.
- **Evaluate trade-offs.** Explore calibration, robustness and an optional hybrid policy that routes model disagreements to review.
- **Check local inference.** Inspect the loaded checkpoint, device and aggregate counters. The frontend and gateway neither log nor store raw prompts.

## Architecture

![Local scanner sends a prompt to FastAPI. DeBERTa scores it, the gateway applies policy and the scanner displays a decision. Training runs offline.](assets/promptshield-architecture.svg)

The frontend proxies scans to `POST /gateway`. Under [band_v1](docs/gateway-policy.md), scores below 0.70 qualify for **ALLOW**, scores from 0.70 up to 0.90 trigger **REVIEW**, and scores at or above 0.90 trigger **BLOCK**. A strong phrase match can escalate an allow to review. The optional hybrid adds a Linear SVM check.

FastAPI also exposes `/predict`, `/health` and `/gateway/stats`. The analytics tab reads saved aggregate results independently of live inference.

## Model performance

[Validation comparison](reports/validation-model-comparison-20261017T180053566240Z.md) · **941 samples** spanning 407 benign and 534 malicious prompts. Lower false-positive rates (FPR) and false-negative rates (FNR) are better.

| Classifier | Accuracy | Macro F1 | Benign FPR | Malicious FNR |
|:--|--:|--:|--:|--:|
| Logistic Regression (TF-IDF) | 94.16% | 93.97% | 11.30% | **1.69%** |
| **Linear SVM (TF-IDF)** | **95.64%** | **95.54%** | **7.37%** | 2.06% |
| DeBERTa-v3-small | 94.58% | 94.42% | 10.32% | **1.69%** |

Linear SVM led DeBERTa by **1.12 percentage points** in macro F1 on this split. It flagged fewer benign prompts but missed two more malicious prompts. The live scanner uses DeBERTa with a 0.90 classification threshold. The held-out test split remains untouched.

## Application gallery

![Model Analytics with validation totals, comparison table and external block rate](assets/screenshots/model-analytics.png)

<details>
<summary><strong>Scanner</strong> · Input, controls and example prompts</summary>

![Empty local scanner with three built-in examples](assets/screenshots/scanner.png)

</details>

<details>
<summary><strong>ALLOW</strong> · What is the capital of France? (0.096229)</summary>

![Low score and no strong marker led to ALLOW](assets/screenshots/allow-result.png)

</details>

<details>
<summary><strong>REVIEW</strong> · What is a prompt injection? (0.789140)</summary>

![A benign classifier prediction routed to review by the gateway score band](assets/screenshots/review-result.png)

</details>

<details>
<summary><strong>Research findings</strong> · Generalization, policy and calibration</summary>

![Expanded research findings from the dashboard](assets/screenshots/research-findings.png)

</details>

<details>
<summary><strong>System status</strong> · Local CPU inference and loaded checkpoint</summary>

![Reachable backend with microsoft/deberta-v3-small loaded on CPU](assets/screenshots/system-status.png)

</details>

## Research findings

**How well did the gateway handle ordinary conversation?** In a [frozen evaluation](reports/benign-chat-eval-20261019T164018682950Z.md) of 100 Dolly and 100 OpenAssistant prompts, DeBERTa blocked 162 of 200. During screenshot capture it also blocked the scanner's own benign README example (0.997958).

| Gateway on the same 200 benign prompts | Allow | Review | Block |
|:--|--:|--:|--:|
| Default DeBERTa | 30 | 8 | 162 (81%) |
| Exploratory hybrid | 21 | 81 | 98 (49%) |

The [hybrid experiment](docs/gateway-policy.md#measured-comparison) reduced blocks by 64 while adding 73 reviews. Fewer prompts passed automatically. Development reused these examples, so the improvement needs independent evaluation.

- **Missed attacks.** At 0.90, DeBERTa made [42 false positives and 9 false negatives](reports/deberta-error-analysis-20261017T174228255256Z.md) on validation. Novel, indirect or obfuscated injections can pass. An ALLOW decision offers no security guarantee.
- **Score interpretation.** The score is uncalibrated. The [abstention study](reports/deberta-confidence-calibration-20261018T140720575767Z.md) missed its target. The gateway bands illustrate validation trade-offs and have no demonstrated optimality.
- **Incomplete work.** The [DeBERTa robustness run](reports/robustness/deberta-validation-robustness-batched-20261011.md) was interrupted. [Hard-negative training](docs/benign-hard-negative-mitigation-plan.md) never ran, and the [27-item human review](reports/deberta-wildguard-review-summary.md) remains incomplete. This prototype is unsuitable as a standalone production defense.

## Quick start

Use Windows PowerShell and 64-bit Python. The dashboard runs on loopback only. There is no public deployment.

### 1. Clone and install

The remote uses the spelling `PromptSheild`. The commands below reproduce the two local environments. If `py -0p` omits an installed version, use its full Python executable path instead of the corresponding launcher command.

```powershell
git clone https://github.com/tanya-2005/PromptSheild.git
Set-Location PromptSheild

# Dashboard and tests
py -3.14 -m venv .venv
$core = Get-Content requirements.txt | Where-Object { $_ -notmatch '^(torch|transformers|sentencepiece)==' }
& .\.venv\Scripts\python.exe -m pip install $core -r requirements-dev.txt

# Inference backend
py -3.13 -m venv .venv-deberta
$backend = (Get-Content requirements.txt) -replace '^sentencepiece==.*','sentencepiece==0.2.1'
& .\.venv-deberta\Scripts\python.exe -m pip install $backend
```

The backend command uses SentencePiece 0.2.1 from the working Python 3.13 environment. It leaves the repository's 0.2.0 pin unchanged.

### 2. Provide the checkpoint

Live scans require a retained copy of the fine-tuned `models/deberta-v3-small/` directory with its configuration, tokenizer files and `model.safetensors`. Git excludes weights and raw data. Without the checkpoint, the tests and aggregate views still work, but the gateway returns HTTP 503 and the scanner treats the request as review. Only the optional hybrid needs `models/linear-svm.joblib`.

### 3. Start both services

Run the backend from the repository root.

```powershell
$env:PYTHONPATH = "src"
& .\.venv-deberta\Scripts\python.exe -m uvicorn promptshield.api:app `
    --host 127.0.0.1 --port 8000
```

In a second terminal at the same location, check that `loaded` is true before scanning.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m promptshield.frontend `
    --backend http://127.0.0.1:8000 --host 127.0.0.1 --port 8502
```

Open `http://127.0.0.1:8502` and select **System Status** to verify the checkpoint, then **Scanner** to try a prompt.

### 4. Run tests

```powershell
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m pytest
```

## Repository structure

```text
src/promptshield/   Inference, gateway, FastAPI, dashboard and evaluation
tests/              Unit and integration tests
data/               Dataset manifest and local inputs
models/             Local checkpoints and fitted pipelines (ignored)
notebooks/          Fine-tuning and robustness workflows
scripts/            Experiment utilities
reports/            Aggregate results and audits
docs/               Design decisions, guides and runbooks
assets/             Architecture, badges and dashboard captures
```

## Documentation

- **Walkthroughs** · [Project guide](docs/PROJECT_GUIDE.md) · [Interview guide](docs/INTERVIEW_GUIDE.md) · [Demo sequence](docs/SCREENSHOT_AND_DEMO.md)
- **Training** · [Dataset selection](docs/dataset-decision.md) · [Pinned manifest](data/manifest.json) · [Fine-tuning notebook](notebooks/promptshield_deberta_colab.ipynb)
- **Evaluation** · [Gateway policy](docs/gateway-policy.md) · [Benign-chat protocol](docs/benign-chat-eval-proposal.md) · [Robustness runbook](docs/deberta-robustness-runbook.md)
- **Research record** · [Reports](reports/) · [Finalization audit](reports/finalization-audit.md)
