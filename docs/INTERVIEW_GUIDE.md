# PromptShield Interview Guide

## 30-second introduction

“PromptShield is a local prompt-injection detection research project. I compared Logistic Regression, Linear SVM, and a fine-tuned DeBERTa-v3-small checkpoint using validation data, then built a FastAPI gateway that turns an uncalibrated model score and deterministic marker rules into Allow, Review, or Block decisions. The project also contains robustness, calibration, external-generalization, and gateway-policy analysis, with documented limitations and no held-out test claims.”

## 60-second explanation

“The project begins with a labeled prompt-injection dataset. I trained TF-IDF Logistic Regression and Linear SVM baselines and fine-tuned DeBERTa separately. On the same 941-row validation split, Linear SVM had the best macro F1 at 95.54%, while the current live checkpoint is DeBERTa. The backend loads the checkpoint locally and exposes `/predict` and `/gateway`. The gateway uses fixed score bands and strong-marker rules, but its score is explicitly uncalibrated. The frontend is a local proxy, not a duplicate inference implementation. A 200-prompt external benign-chat evaluation found 81% hard-blocking, so the project preserves this serious generalization limitation instead of hiding it.”

## Repository walkthrough

- `src/promptshield/api.py`: FastAPI routes and lifespan model loading
- `src/promptshield/inference.py`: local DeBERTa loading and prediction
- `src/promptshield/gateway.py`: band_v1 and fail-closed behavior
- `src/promptshield/frontend.py`: loopback-only dashboard and aggregate insights
- `src/promptshield/baseline.py`: Logistic Regression pipeline
- `src/promptshield/svm_experiment.py`: Linear SVM comparison
- `src/promptshield/model_comparison.py`: three-model validation report
- `src/promptshield/robustness.py`: robustness evaluation infrastructure
- `src/promptshield/confidence_calibration.py`: calibration study
- `src/promptshield/benign_chat_eval.py`: external benign-chat protocol
- `docs/gateway-policy.md`: detailed gateway trade-offs
- `reports/`: aggregate-only completed results

## Common ML questions

**What is the task?** Binary classification: benign versus malicious prompt-injection text.

**How were the datasets split?** A pinned training/validation/test split is documented in `data/manifest.json`. The project used training and validation but never loaded test.

**Why TF-IDF?** It creates sparse lexical features that are efficient for linear classifiers and easy to compare.

**Why Linear SVM might outperform DeBERTa?** The model size, dataset, training procedure, class balance, and lexical structure matter. Linear SVM may fit the validation distribution more effectively, but a validation result does not prove real-world or test superiority.

**Are the model scores probabilities?** No. Logistic Regression is not guaranteed calibrated, Linear SVM decision values are not probabilities, and DeBERTa softmax has no calibration claim.

**How is macro F1 used?** It averages F1 across both classes and therefore reflects each class rather than only overall accuracy.

**What is FPR/FNR?** Benign false-positive rate measures benign rows predicted malicious. Malicious false-negative rate measures malicious rows predicted benign.

**Why didn't you claim test performance?** The test split was deliberately preserved until an independent held-out evaluation; no test selection or optimization occurred.

## NLP and transformer questions

**What is fine-tuning?** It updates a pretrained language model on the project's labeled examples.

**What is DeBERTa?** A transformer encoder based on contextual representations, with disentangled attention concepts. It is not a generative LLM.

**Why 128 tokens?** It is the configured serving/training sequence length visible in `src/promptshield/inference.py` and the training modules.

**What are logits and softmax?** Logits are raw model outputs. Softmax converts two logits into two relative values summing to one, but that does not make them calibrated probabilities.

**How are prompts truncated?** The tokenizer uses padding and truncation to 128 tokens in inference.

**What could hurt transformer performance?** Domain shift, label noise, lexical overlap, obfuscated prompts, and external benign language unseen during training.

## FastAPI and architecture questions

**How does FastAPI load the model?** The app lifespan calls `gateway_service.load()` or `service.load()`. Load failure is stored and returned through health/inference 503 behavior.

**How is local-only inference enforced?** `local_files_only=True` is used for tokenizer and model loading.

**How does the frontend communicate?** It uses the Python standard-library HTTP transport and forwards `/gateway` requests.

**Why reject non-loopback binds?** The project is intended to keep prompt text on the local machine.

**How are privacy properties enforced?** The gateway response contains fixed reason codes and marker rule names, not raw prompt text. Counters are aggregate integers.

**Why is unavailable model fail-closed?** The API returns 503 and fixed text; callers must treat it as Review, because a completed check did not occur.

## Gateway questions

**What does Review mean?** A human or higher-trust process should make the final decision.

**Why strong markers escalate to Review, not Block?** Marker rules can identify mention or discussion rather than use of an injection. Blocking on lexical phrases alone would create avoidable false positives.

**What does hybrid mode do?** It compares DeBERTa and Linear SVM outside the review band. Agreement may allow/block and disagreement becomes review.

**Is hybrid a solution?** No. It reduced reused-example hard blocks but increased review volume and was not independently validated.

## AI security questions

**Can PromptShield stop all injection?** No. It can miss novel or obfuscated attacks and has poor external benign-chat generalization.

**What is the difference between detector and policy?** The detector produces a score; the gateway adds review capacity and thresholds.

**What did external evaluation show?** The DeBERTa gateway blocked 162/200 public benign-chat prompts in one frozen 200-example run.

**Did hard-negative mitigation solve that?** No. Its code and tests exist, but training never ran and no candidate checkpoint exists.

**What remains incomplete?** Held-out test evaluation, human wildguard review, and the mitigation run.

## Honest model answers

- “I don't know whether held-out test performance would preserve the validation ranking.”
- “I can describe why SVM outperformed in validation, but not claim real-world superiority.”
- “The 81% external block rate is evidence of poor generalization, not a production deployment statistic.”
- “The hybrid result used reused examples and therefore cannot support an independent generalization claim.”
- “The project is a research prototype with no claim of guaranteed detection or production readiness.”
