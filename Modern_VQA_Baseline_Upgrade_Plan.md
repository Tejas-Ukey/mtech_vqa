# Modern VQA Baseline Upgrade Plan

## Current Repo State

The repo contains:

- `2024_elsevier published nilarnab rppr.pdf`: baseline paper by Goel et al., Neurocomputing 2024.
- `raf-qa-dataset-creation.ipynb`: creates RAF-DB compound emotion yes/no VQA pairs.
- `phase2-3(1).ipynb`: fine-tunes `llava-hf/llava-1.5-7b-hf` with QLoRA.
- `phase4-5-evaluation-interference.ipynb`: evaluates the LoRA model.
- `vqa-ui.ipynb`: Gradio UI with emotion-question routing.
- `AU_Grounded_Emotion_VQA_Blueprint.md`: proposed future work for AU-grounded reasoning.

The notebook output reports:

- Base paper end-to-end VQA accuracy: 0.7400
- Current LLaVA-1.5 QLoRA accuracy: 0.8782
- Current precision/recall/F1: 0.8767 / 0.8801 / 0.8784

## Baseline Validity Issues To Fix First

These are blockers for a defensible research claim:

1. The evaluation set has 3,168 samples, not the baseline paper's 4,752 pairs.
   - The paper asks all 6 basic-emotion questions per image: 2 positive + 4 negative.
   - The notebook samples only 2 negatives, creating 4 questions per image.

2. The training/evaluation split is row-level, not image-level.
   - Multiple QA rows from the same image can appear in both train and eval.
   - This leaks visual information and inflates eval accuracy.

3. Final evaluation appears to run on the same JSONL used for training.
   - `phase4-5-evaluation-interference.ipynb` loads the full `DATA_PATH`, not a held-out image split.

4. Notebook source and outputs are inconsistent.
   - Local dataset code checks `img_name.startswith("train_")`.
   - Evaluation outputs show `test_001_aligned.jpg`.
   - Reproducibility needs one canonical dataset-generation script with saved split manifests.

5. The training collator trains on the whole prompt, not only the assistant answer.
   - Labels should mask the user/image prompt and compute loss only over assistant tokens.

## Target Claim

A strong paper claim should not be only "higher accuracy than the 2024 baseline." A better target is:

> A modern face-aware VLM with AU-grounded supervision improves compound emotion VQA accuracy under image-level held-out evaluation, while producing verifiable facial-action explanations and transferring better to cross-dataset compound-expression data.

## Recommended Model Stack

Run these in order:

1. Clean baseline: LLaVA-1.5-7B QLoRA
   - Keep this for continuity with the current repo.
   - Re-run with strict image-level splits and answer-only loss.

2. Strong open VLM baseline: Qwen2.5-VL-7B-Instruct
   - Better modern general visual reasoning than LLaVA-1.5.
   - Use LoRA/QLoRA on the same RAF-DB VQA format.

3. Efficient comparison: PaliGemma 2 Mix 3B or 10B
   - Good for Kaggle/Colab budgets.
   - Useful as a smaller reproducible baseline.

4. Face-specialized comparison: Face-LLaVA, if code/checkpoints are usable
   - Stronger alignment with face-centered tasks.
   - Use as either direct baseline or teacher for synthetic rationales.

5. Optional upper-bound: InternVL3 8B
   - Use for zero-shot and prompt-only comparison if fine-tuning is costly.

## Core Improvement Ideas

### 1. AU-Grounded Multi-Task SFT

For each face image, train the model to emit structured output:

```text
<aus> AU06, AU12, AU01, AU02 </aus>
<emotion_components> happy, surprised </emotion_components>
<compound> happily-surprised </compound>
<answer> yes </answer>
```

Train tasks:

- Basic emotion yes/no question.
- Compound class classification.
- AU presence prediction.
- Region-specific facial action question.
- Explanation generation from AU evidence.

This follows the direction of recent facial-expression VQA work: synthesize VQA from emotion labels and AU annotations, then instruction-tune a VLM.

### 2. Hard Negative Mining

Current negatives are random. Replace with hard negatives:

- For `happily-surprised`, use `fearfully-surprised`, `disgustedly-surprised`, `sadly-surprised` as hard negatives.
- For `sadly-angry`, use `fearfully-angry`, `angrily-disgusted`, `sadly-disgusted`.

This should improve the classes that are visually confusable.

### 3. Label Distribution Learning

Compound emotions are inherently soft. Instead of training only binary yes/no:

- Convert each compound label to a 6-dimensional component vector.
- Add soft targets from AU intensities or model/teacher confidence.
- Report top-1 accuracy, macro-F1, and component-level F1.

### 4. Face Crop + Context Dual Image

Emotion questions need the face; general VQA needs the whole scene. Train with both:

- Cropped aligned face as primary image for emotion classification.
- Original full image for count/context questions.

At inference, route with MTCNN/RetinaFace, but evaluate routing failures explicitly.

### 5. Cross-Dataset Transfer

Add at least one external test:

- C-EXPR-DB if accessible.
- AffectNet compound subset or another facial-expression dataset as fallback.
- Do not tune on this set.

Report:

- RAF-DB image-held-out accuracy/F1.
- Cross-dataset zero-shot accuracy/F1.
- AU faithfulness.
- Explanation consistency.

## Experiment Table

| ID | Model | Training Data | AU Supervision | Split | Main Purpose |
|---|---|---|---|---|---|
| A0 | Base paper | Published result | No | Paper protocol | Historical baseline |
| A1 | LLaVA-1.5 QLoRA | RAF VQA | No | image-level | Clean reproduction |
| A2 | LLaVA-1.5 QLoRA | RAF VQA + hard negatives | No | image-level | Data improvement |
| B1 | Qwen2.5-VL-7B QLoRA | RAF VQA | No | image-level | Modern backbone |
| B2 | Qwen2.5-VL-7B QLoRA | RAF VQA + AU traces | Yes | image-level | Main proposed model |
| B3 | PaliGemma 2 Mix | RAF VQA + AU traces | Yes | image-level | Efficient baseline |
| C1 | Face-LLaVA | zero-shot/fine-tuned | Optional | image-level | Face-specialized comparison |

## Minimum Publishable Metrics

Report all of these:

- Accuracy
- Macro-F1
- Per-class precision/recall/F1
- Confusion matrix over 11 compound classes
- Component-level F1 over 6 basic emotions
- AU precision/recall/F1 against external AU detector outputs
- Explanation faithfulness: mentioned AUs vs detected AUs
- Cross-dataset zero-shot accuracy/F1

## Implementation Order

1. Replace notebooks with scripts or a clean notebook pipeline:
   - `create_splits.py`
   - `build_vqa_dataset.py`
   - `train_vlm_lora.py`
   - `evaluate_vqa.py`
   - `extract_aus.py`

2. Save immutable split files:
   - `splits/raf_train_images.txt`
   - `splits/raf_val_images.txt`
   - `splits/raf_test_images.txt`

3. Rebuild the VQA dataset with all 6 questions per image.

4. Fix answer-only label masking.

5. Re-run LLaVA-1.5 QLoRA as the clean baseline.

6. Run Qwen2.5-VL-7B QLoRA.

7. Add AU extraction and structured AU traces.

8. Run hard-negative and AU-ablation experiments.

9. Add C-EXPR-DB or fallback cross-dataset evaluation.

## Recent Work To Cite

- Goel et al., 2024, "A visual question and answering system with support for compound emotions using facial landmark identification with MediaPipe and CNN classifier", Neurocomputing.
- Emotion-LLaMA, NeurIPS 2024: multimodal emotion recognition and reasoning with instruction tuning.
- Exp-VQA, 2025: facial expression VQA using synthesized VQA pairs from emotion and AU annotations.
- Face-LLaVA, 2025: face-centered instruction tuning for facial expression and attribute understanding.
- Qwen2.5-VL technical report, 2025: modern open VLM backbone.
- InternVL3, 2025: strong open-source multimodal model family.
- PaliGemma 2 Mix, 2025: efficient instruction VLM family for VQA and related tasks.
- LLaVA-OneVision, 2024: stronger transfer across image, multi-image, and video tasks.

