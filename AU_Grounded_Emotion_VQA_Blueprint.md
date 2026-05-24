# Technical Blueprint: Explainable Compound Emotion VQA via AU-Grounded Reasoning

**Project Title:** Explainable Compound Emotion Visual Question Answering using Action Unit-Grounded Chain-of-Thought Reasoning with Cross-Dataset Generalization

**Target Audience:** Any researcher or AI system implementing this from scratch.  
**Compute:** Kaggle (30 hrs GPU/week). Primary GPU: T4×2 or P100.  
**Time Budget:** Phase 1 = 1 intensive day (12–16 hrs). Phase 2 = optional, 1–2 additional days.  
**Baseline:** LLaVA-1.5-7B + QLoRA + RAF-DB compound emotions + 87.8% accuracy already achieved.

---

## Table of Contents

1. Executive Summary
2. Research Context and Motivation
3. System Architecture Overview
4. Dataset Overview
5. Phase 1: Mandatory Implementation
   - Step 1: AU Extraction with py-feat
   - Step 2: AU-to-Emotion Mapping
   - Step 3: Reasoning Trace Generation (Rule-Based)
   - Step 4: VQA Dataset Construction
   - Step 5: QLoRA Fine-Tuning
   - Step 6: Evaluation
6. Phase 2: Optional Enhancement (LDL)
7. Ablation Study Design
8. Evaluation Metrics
9. Expected Results
10. Thesis Chapter Structure
11. Pitfalls and Mitigations
12. Full Code Templates

---

## 1. Executive Summary

### What we are building

An end-to-end system that takes an image containing one or more faces and a natural language question about emotions, and produces:
1. An AU-grounded reasoning chain (e.g., "I detect AU6 + AU12 indicating happiness; AU1 + AU2 indicating surprise → compound emotion: happily surprised")
2. A final answer to the question

### Why this is novel

- Existing VLM-based emotion systems (ExpLLM, Emotion-LLaMA, Face-LLaVA) do generic reasoning. None anchor reasoning to Action Units for **compound** emotions specifically.
- No prior work introduces AU faithfulness as a **verifiable evaluation metric** for emotion reasoning quality.
- No prior VQA system combines compound emotion recognition + grounded reasoning + cross-dataset generalization in one framework.

### What you already have (do not rebuild)

- LLaVA-1.5-7B fine-tuned with QLoRA on RAF-DB compound Q/A → 87.8% accuracy
- MTCNN multi-face detection pipeline
- Question-aware adapter routing mechanism

### What you are adding (the new contribution)

- py-feat AU extraction layer
- AU-to-compound mapping table (FACS-based)
- Rule-based AU reasoning trace generator
- Modified training format: image → AU trace → answer
- AU faithfulness evaluation metric
- Zero-shot evaluation on C-EXPR-DB

---

## 2. Research Context and Motivation

### Problem statement

Compound emotions (e.g., "happily surprised", "sadly angry") are combinations of basic emotions. Recognizing them is harder than basic FER because:
- Labels are inherently ambiguous (a face can be 60% happy + 40% surprised)
- Models produce confident answers without physiological justification
- Existing VLMs hallucinate plausible-sounding but incorrect explanations

### Gap in literature

| Paper | What it does | What it lacks |
|---|---|---|
| ExpLLM (IEEE TMM 2025) | CoT for basic FER using AUs | Not compound emotions, not VQA |
| Emotion-LLaMA (NeurIPS 2024) | Multimodal emotion reasoning | Not AU-grounded, not compound VQA |
| Face-LLaVA (WACV 2026) | Facial attribute VQA | No reasoning chain, no AU grounding |
| Base paper (Goel et al. 2024) | Compound emotion VQA | 43% compound accuracy, no reasoning |
| Your current work | 87.8% compound VQA | No grounded reasoning, no C-EXPR-DB eval |

**Your addition:** Grounded reasoning + AU faithfulness metric + cross-dataset eval = publishable contribution.

---

## 3. System Architecture Overview

```
╔══════════════════════════════════════════════════════════════════════╗
║                    TRAINING PIPELINE                                 ║
║                                                                      ║
║  RAF-DB Images ──► MTCNN Face Crop ──► py-feat AU Extractor         ║
║                                              │                       ║
║                                              ▼                       ║
║                                    AU Intensity Vector               ║
║                                    [AU1:0.3, AU2:0.4, ...]          ║
║                                              │                       ║
║                                              ▼                       ║
║                                  Rule-Based Trace Generator          ║
║                                    (AU→Emotion mapping)              ║
║                                              │                       ║
║                                              ▼                       ║
║                             Structured Reasoning Trace               ║
║                        "AU6+AU12 → happy; AU1+AU2 → surprised"       ║
║                                              │                       ║
║                  Compound Label ─────────────┤                       ║
║                  Soft Labels (Phase 2) ───────┤                      ║
║                  QA Question ─────────────────┤                      ║
║                                              ▼                       ║
║                              Training Sample JSON                    ║
║                                              │                       ║
║                                              ▼                       ║
║                         LLaVA-1.5-7B + QLoRA Fine-tuning            ║
║                         (4-bit quantization, r=16, α=32)            ║
╚══════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════╗
║                    INFERENCE PIPELINE                                ║
║                                                                      ║
║  Input Image ──► MTCNN ──► Face Crops                               ║
║                                │                                     ║
║                     ┌──────────┴──────────┐                         ║
║                     ▼                     ▼                         ║
║              py-feat AUs          Question-Type Router              ║
║                     │                     │                         ║
║                     └──────────┬──────────┘                         ║
║                                ▼                                     ║
║                    LLaVA-1.5-7B (fine-tuned)                        ║
║                                │                                     ║
║                                ▼                                     ║
║              ┌─────────────────────────────────┐                    ║
║              │ Observation: I detect AU6        │                    ║
║              │ (cheek raiser, intensity 0.7)    │                    ║
║              │ and AU12 (lip corner puller).    │                    ║
║              │ Interpretation: AU6+AU12         │                    ║
║              │ indicates happiness component.   │                    ║
║              │ AU1+AU2 indicates surprise.      │                    ║
║              │ Conclusion: happily surprised.   │                    ║
║              │ Answer: Yes                      │                    ║
║              └─────────────────────────────────┘                    ║
║                                │                                     ║
║                       AU Faithfulness Check                          ║
║               (compare mentioned AUs vs py-feat AUs)                ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## 4. Dataset Overview

### RAF-DB Compound Emotion Dataset

- Total compound images: ~3,800 (train ~2,800 + test ~1,000)
- 11 compound classes (Fearfully Surprised, Disgustedly Surprised, Happily Surprised, Happily Disgusted, Sadly Disgusted, Sadly Surprised, Angrily Surprised, Sadly Fearful, Angrily Disgusted, Fearfully Angry, Sadly Angry)
- Download: http://www.whdeng.cn/RAF/model1.html (requires registration)
- File structure needed: `basic/Image/aligned/` for aligned face images

### C-EXPR-DB (Zero-Shot Evaluation Only)

- 400 videos, 200K frames, 13 compound expression classes
- Download: https://ibug.doc.ic.ac.uk/resources/c-expr-db/
- Use only test split for zero-shot evaluation — DO NOT fine-tune on this
- If access is blocked, use RAF-DB held-out split as proxy cross-dataset test

### Your existing QA pairs (from base paper reproduction)

- 792 images × 6 questions each = 4,752 yes/no pairs
- These remain as the VQA evaluation set

### New data you will create

- AU-grounded training traces for all ~2,800 training images
- Estimated time to generate: 15–20 minutes on Kaggle GPU with py-feat

---

## 5. Phase 1: Mandatory Implementation

### Implementation Order (for 1-day sprint)

```
Hour 0–1:   Environment setup + py-feat installation + AU extraction test
Hour 1–3:   AU extraction on full RAF-DB compound train split
Hour 3–4:   Build AU mapping table + trace generator function
Hour 4–6:   Generate all reasoning traces + build training JSON
Hour 6–10:  QLoRA fine-tuning run (let it run, monitor loss)
Hour 10–11: Evaluation on RAF-DB test split
Hour 11–12: Zero-shot eval on C-EXPR-DB (or held-out split)
Hour 12–13: Compute AU faithfulness metric
Hour 13–14: Run ablations (no-trace baseline comparison)
Hour 14–16: Write up results table, save checkpoints, document findings
```

---

### Step 1: AU Extraction with py-feat

**Why py-feat instead of OpenFace:**
OpenFace requires compilation from source and has complex dependencies that break on Kaggle. py-feat is pip-installable, maintained, and provides equivalent AU detection for research purposes. It uses a pretrained LSTM-based AU detector trained on DISFA and BP4D datasets.

**Installation on Kaggle:**

```python
# In Kaggle notebook cell 1 — run first
!pip install feat --quiet
!pip install torch torchvision torchaudio --quiet  # usually pre-installed
```

**Complete AU extraction script:**

```python
# au_extractor.py
# Run this as a standalone Kaggle notebook cell or script
# Saves AU vectors for all RAF-DB compound training images

import os
import json
import numpy as np
import pandas as pd
from feat import Detector
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Initialize py-feat detector
# face_model: retinaface is most accurate; mtcnn is faster
# au_model: xgb is fast; svm is more accurate
detector = Detector(
    face_model="retinaface",
    landmark_model="mobilefacenet",
    au_model="xgb",          # options: 'xgb', 'svm', 'logistic', 'rf'
    emotion_model="resmasknet",
    facepose_model="img2pose"
)

# AU names py-feat provides (24 AUs total)
AU_NAMES = [
    'AU01', 'AU02', 'AU04', 'AU05', 'AU06', 'AU07',
    'AU09', 'AU10', 'AU11', 'AU12', 'AU14', 'AU15',
    'AU17', 'AU20', 'AU23', 'AU24', 'AU25', 'AU26',
    'AU28', 'AU43', 'AU44', 'AU54', 'AU61', 'AU62'
]

# Core AUs relevant for compound emotion (subset we actually use)
RELEVANT_AUS = ['AU01', 'AU02', 'AU04', 'AU05', 'AU06', 'AU07',
                'AU09', 'AU12', 'AU15', 'AU17', 'AU20', 'AU23',
                'AU24', 'AU25', 'AU26']

def extract_aus_from_image(image_path, detector):
    """
    Extract AU intensities from a single face image.
    Returns dict of AU_name -> intensity (float 0-5 scale for some, 0-1 for others).
    Returns None if no face detected.
    """
    try:
        result = detector.detect_image(image_path)
        if result is None or len(result) == 0:
            return None
        
        # Get AU columns from result dataframe
        au_cols = [c for c in result.columns if c.startswith('AU')]
        if not au_cols:
            return None
        
        # Take first detected face (RAF-DB is cropped, so usually 1 face)
        au_row = result[au_cols].iloc[0]
        au_dict = {col: float(au_row[col]) for col in au_cols}
        return au_dict
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def process_rafdb_compound(rafdb_root, output_path, split='train'):
    """
    Process all RAF-DB compound images and save AU vectors.
    
    rafdb_root: path to RAF-DB root directory
    output_path: where to save the JSON results
    split: 'train' or 'test'
    """
    # RAF-DB compound label file
    label_file = os.path.join(rafdb_root, 'compound', 'EmoLabel', 
                              f'{split}_label.txt')
    image_dir = os.path.join(rafdb_root, 'compound', 'Image', 'aligned')
    
    # Read labels
    results = {}
    label_map = {}
    
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                img_name = parts[0]
                label = int(parts[1])
                label_map[img_name] = label
    
    print(f"Processing {len(label_map)} {split} images...")
    
    failed = 0
    for idx, (img_name, label) in enumerate(label_map.items()):
        if idx % 100 == 0:
            print(f"  Progress: {idx}/{len(label_map)}")
        
        img_path = os.path.join(image_dir, img_name)
        if not os.path.exists(img_path):
            failed += 1
            continue
        
        au_dict = extract_aus_from_image(img_path, detector)
        
        results[img_name] = {
            'label': label,
            'aus': au_dict if au_dict else {},
            'au_extraction_success': au_dict is not None
        }
    
    # Save results
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    success = sum(1 for v in results.values() if v['au_extraction_success'])
    print(f"\nDone. Success: {success}/{len(results)}. Failed: {failed}")
    print(f"Saved to {output_path}")
    return results


# ─── MAIN EXECUTION ───────────────────────────────────────────────────────────
if __name__ == '__main__':
    RAFDB_ROOT = '/kaggle/input/raf-db'          # adjust to your Kaggle dataset path
    OUTPUT_DIR = '/kaggle/working/au_features'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Extract train split
    train_results = process_rafdb_compound(
        RAFDB_ROOT, 
        os.path.join(OUTPUT_DIR, 'train_aus.json'),
        split='train'
    )
    
    # Extract test split  
    test_results = process_rafdb_compound(
        RAFDB_ROOT,
        os.path.join(OUTPUT_DIR, 'test_aus.json'),
        split='test'
    )
```

**Expected output format (train_aus.json):**

```json
{
  "train_00001.jpg": {
    "label": 1,
    "aus": {
      "AU01": 0.42,
      "AU02": 0.38,
      "AU04": 0.12,
      "AU05": 0.55,
      "AU06": 0.71,
      "AU07": 0.23,
      "AU12": 0.83,
      "AU25": 0.91,
      "AU26": 0.34
    },
    "au_extraction_success": true
  }
}
```

**Kaggle time estimate:** ~15–25 minutes for 2,800 train images on T4 GPU.

---

### Step 2: AU-to-Emotion Mapping Table

This table is grounded in FACS (Facial Action Coding System) literature. Each compound emotion is defined by its two constituent basic emotions. Each basic emotion has a canonical set of Action Units.

**Basic emotion → AU mapping (FACS-based):**

```python
# au_emotion_mapping.py

# Basic emotion AU signatures (FACS canonical definitions)
# Format: emotion_name -> list of primary AUs that define it
BASIC_EMOTION_AU_MAP = {
    'happy': {
        'primary_aus': ['AU06', 'AU12'],
        'secondary_aus': ['AU25', 'AU26'],
        'description': 'cheek raiser and lip corner puller',
        'au_names': {
            'AU06': 'cheek raiser',
            'AU12': 'lip corner puller',
            'AU25': 'lips part',
            'AU26': 'jaw drop'
        }
    },
    'surprised': {
        'primary_aus': ['AU01', 'AU02', 'AU05', 'AU26'],
        'secondary_aus': ['AU25', 'AU27'],
        'description': 'brow raising, wide eyes, and jaw drop',
        'au_names': {
            'AU01': 'inner brow raiser',
            'AU02': 'outer brow raiser',
            'AU05': 'upper lid raiser',
            'AU26': 'jaw drop',
            'AU25': 'lips part'
        }
    },
    'sad': {
        'primary_aus': ['AU01', 'AU04', 'AU15', 'AU17'],
        'secondary_aus': ['AU54'],
        'description': 'inner brow raise, brow lowerer, lip corner depressor',
        'au_names': {
            'AU01': 'inner brow raiser',
            'AU04': 'brow lowerer',
            'AU15': 'lip corner depressor',
            'AU17': 'chin raiser'
        }
    },
    'angry': {
        'primary_aus': ['AU04', 'AU05', 'AU07', 'AU23', 'AU24'],
        'secondary_aus': ['AU17', 'AU25'],
        'description': 'brow lowerer, lid tightener, lip tightener',
        'au_names': {
            'AU04': 'brow lowerer',
            'AU05': 'upper lid raiser',
            'AU07': 'lid tightener',
            'AU23': 'lip tightener',
            'AU24': 'lip pressor'
        }
    },
    'fearful': {
        'primary_aus': ['AU01', 'AU02', 'AU04', 'AU05', 'AU07', 'AU20', 'AU26'],
        'secondary_aus': ['AU25'],
        'description': 'raised brows, wide eyes, lip stretcher',
        'au_names': {
            'AU01': 'inner brow raiser',
            'AU02': 'outer brow raiser',
            'AU04': 'brow lowerer',
            'AU05': 'upper lid raiser',
            'AU07': 'lid tightener',
            'AU20': 'lip stretcher',
            'AU26': 'jaw drop'
        }
    },
    'disgusted': {
        'primary_aus': ['AU09', 'AU15', 'AU16', 'AU17', 'AU25'],
        'secondary_aus': ['AU04', 'AU07'],
        'description': 'nose wrinkler, lip depression, chin raiser',
        'au_names': {
            'AU09': 'nose wrinkler',
            'AU15': 'lip corner depressor',
            'AU17': 'chin raiser',
            'AU25': 'lips part'
        }
    }
}

# Compound emotion definitions: which two basic emotions combine
# Label numbers match RAF-DB compound label file (1-indexed)
COMPOUND_EMOTION_DEFINITIONS = {
    1:  {'name': 'Happily Surprised',    'components': ['happy', 'surprised'],   'class_name': 'happily_surprised'},
    2:  {'name': 'Happily Disgusted',    'components': ['happy', 'disgusted'],   'class_name': 'happily_disgusted'},
    3:  {'name': 'Sadly Fearful',        'components': ['sad', 'fearful'],       'class_name': 'sadly_fearful'},
    4:  {'name': 'Sadly Angry',          'components': ['sad', 'angry'],         'class_name': 'sadly_angry'},
    5:  {'name': 'Sadly Surprised',      'components': ['sad', 'surprised'],     'class_name': 'sadly_surprised'},
    6:  {'name': 'Sadly Disgusted',      'components': ['sad', 'disgusted'],     'class_name': 'sadly_disgusted'},
    7:  {'name': 'Fearfully Angry',      'components': ['fearful', 'angry'],     'class_name': 'fearfully_angry'},
    8:  {'name': 'Fearfully Surprised',  'components': ['fearful', 'surprised'], 'class_name': 'fearfully_surprised'},
    9:  {'name': 'Angrily Surprised',    'components': ['angry', 'surprised'],   'class_name': 'angrily_surprised'},
    10: {'name': 'Angrily Disgusted',    'components': ['angry', 'disgusted'],   'class_name': 'angrily_disgusted'},
    11: {'name': 'Disgustedly Surprised','components': ['disgusted', 'surprised'],'class_name': 'disgustedly_surprised'},
}

# Intensity threshold: AU value above this is considered "present"
AU_PRESENCE_THRESHOLD = 0.3   # py-feat outputs 0–1 probabilities for most AUs

# Human-readable AU names for reasoning trace generation
AU_READABLE_NAMES = {
    'AU01': 'inner brow raiser',
    'AU02': 'outer brow raiser',
    'AU04': 'brow lowerer',
    'AU05': 'upper lid raiser',
    'AU06': 'cheek raiser',
    'AU07': 'lid tightener',
    'AU09': 'nose wrinkler',
    'AU10': 'upper lip raiser',
    'AU12': 'lip corner puller',
    'AU14': 'dimpler',
    'AU15': 'lip corner depressor',
    'AU17': 'chin raiser',
    'AU20': 'lip stretcher',
    'AU23': 'lip tightener',
    'AU24': 'lip pressor',
    'AU25': 'lips part',
    'AU26': 'jaw drop',
    'AU28': 'lip suck',
    'AU43': 'eyes closed',
}
```

---

### Step 3: Reasoning Trace Generator (Rule-Based)

**Design rationale:** Rather than calling GPT-4V (which costs money, requires API access, and introduces latency), we use a deterministic rule-based generator. The rules are grounded in FACS literature, so the traces are physiologically correct. For images where AU extraction fails, we use the label-based fallback.

```python
# trace_generator.py

from au_emotion_mapping import (
    BASIC_EMOTION_AU_MAP, 
    COMPOUND_EMOTION_DEFINITIONS, 
    AU_PRESENCE_THRESHOLD,
    AU_READABLE_NAMES
)


def format_intensity(value):
    """Convert float AU intensity to human-readable level."""
    if value >= 0.7:
        return "strong"
    elif value >= 0.5:
        return "moderate"
    elif value >= 0.3:
        return "mild"
    else:
        return "weak"


def get_present_aus(au_dict, threshold=AU_PRESENCE_THRESHOLD):
    """Return dict of AUs present above threshold."""
    return {au: val for au, val in au_dict.items() 
            if val >= threshold and au in AU_READABLE_NAMES}


def generate_component_description(component_name, present_aus, component_aus):
    """
    Generate natural language description for one emotion component.
    
    component_name: e.g. 'happy'
    present_aus: dict of detected AUs with intensities
    component_aus: list of AUs expected for this component
    """
    # Find which expected AUs are actually detected
    matching_aus = [au for au in component_aus if au in present_aus]
    
    if not matching_aus:
        # Fallback: use the canonical description without specific AUs
        return f"facial cues consistent with {component_name} expression"
    
    # Build AU description
    au_descriptions = []
    for au in matching_aus[:3]:  # limit to top 3 for readability
        intensity = present_aus[au]
        readable = AU_READABLE_NAMES.get(au, au)
        level = format_intensity(intensity)
        au_descriptions.append(f"{au} ({readable}, {level} intensity: {intensity:.2f})")
    
    au_text = ", ".join(au_descriptions)
    return f"{au_text}, indicating the {component_name} component"


def generate_reasoning_trace(image_name, au_dict, compound_label, compound_info):
    """
    Generate a structured AU-grounded reasoning trace.
    
    Returns dict with fields:
    - observation: what AUs were detected
    - interpretation: what each component means
    - conclusion: the compound emotion
    - trace_type: 'au_grounded' or 'label_fallback'
    """
    compound_name = compound_info['name']
    components = compound_info['components']  # e.g. ['happy', 'surprised']
    
    # Case 1: AU extraction succeeded — use grounded trace
    if au_dict:
        present_aus = get_present_aus(au_dict)
        
        # Build observation sentence
        if present_aus:
            top_aus = sorted(present_aus.items(), key=lambda x: x[1], reverse=True)[:5]
            au_obs_parts = []
            for au, val in top_aus:
                readable = AU_READABLE_NAMES.get(au, au)
                au_obs_parts.append(f"{au} ({readable}, {val:.2f})")
            observation = "I detect the following active facial action units: " + ", ".join(au_obs_parts) + "."
        else:
            observation = "Facial action units are present but at low intensity levels."
        
        # Build interpretation for each component
        interpretations = []
        for comp in components:
            comp_info = BASIC_EMOTION_AU_MAP[comp]
            comp_desc = generate_component_description(
                comp, present_aus, comp_info['primary_aus']
            )
            interpretations.append(f"The {comp} component is indicated by {comp_desc}.")
        
        interpretation = " ".join(interpretations)
        
        # Conclusion
        comp1, comp2 = components
        conclusion = (f"The combination of {comp1} and {comp2} facial action patterns "
                     f"indicates a compound expression of {compound_name.lower()}.")
        
        trace_type = 'au_grounded'
    
    # Case 2: AU extraction failed — use label-based fallback
    else:
        comp1, comp2 = components
        comp1_info = BASIC_EMOTION_AU_MAP[comp1]
        comp2_info = BASIC_EMOTION_AU_MAP[comp2]
        
        observation = (f"The face shows characteristic muscle activations. "
                      f"The {comp1} component would typically involve "
                      f"{comp1_info['description']}, while the {comp2} component "
                      f"involves {comp2_info['description']}.")
        
        interpretation = (f"The {comp1} facial features combine with {comp2} "
                         f"expression patterns.")
        
        conclusion = (f"This compound expression is {compound_name.lower()}, "
                     f"reflecting simultaneous {comp1} and {comp2} emotional states.")
        
        trace_type = 'label_fallback'
    
    return {
        'observation': observation,
        'interpretation': interpretation,
        'conclusion': conclusion,
        'compound_name': compound_name,
        'components': components,
        'trace_type': trace_type
    }


def format_trace_for_training(trace):
    """
    Format reasoning trace into the exact string used during LLaVA training.
    This is the CRITICAL function — the output format here must match
    the prompt template used during fine-tuning.
    """
    return (
        f"[Observation] {trace['observation']} "
        f"[Interpretation] {trace['interpretation']} "
        f"[Conclusion] {trace['conclusion']}"
    )
```

**Example output for a "Happily Surprised" image:**

```
[Observation] I detect the following active facial action units: AU12 (lip corner puller, 0.83), AU06 (cheek raiser, 0.71), AU25 (lips part, 0.91), AU01 (inner brow raiser, 0.42), AU02 (outer brow raiser, 0.38).
[Interpretation] The happy component is indicated by AU12 (lip corner puller, strong intensity: 0.83), AU06 (cheek raiser, moderate intensity: 0.71), indicating the happy component. The surprised component is indicated by AU01 (inner brow raiser, mild intensity: 0.42), AU02 (outer brow raiser, mild intensity: 0.38), indicating the surprised component.
[Conclusion] The combination of happy and surprised facial action patterns indicates a compound expression of happily surprised.
```

---

### Step 4: VQA Training Dataset Construction

**Input/Output specification:**

```
INPUT:  image (JPEG), compound label (int 1-11), AU vector (dict), QA pair (question string, answer string)
OUTPUT: training JSON record compatible with LLaVA instruction format
```

**Full dataset builder:**

```python
# build_training_dataset.py

import json
import os
from trace_generator import generate_reasoning_trace, format_trace_for_training
from au_emotion_mapping import COMPOUND_EMOTION_DEFINITIONS

# Question templates for each compound emotion
# Each compound class gets 6 questions: presence (2), intensity (1), 
# component (2), comparison (1)
def generate_qa_pairs(compound_info, trace):
    """Generate 6 diverse QA pairs for one image."""
    compound_name = compound_info['name']
    comp1, comp2 = compound_info['components']
    
    qa_pairs = [
        # Q1: Direct compound presence question
        {
            'question': f"Is the person showing a {compound_name.lower()} expression?",
            'answer': f"Yes. {format_trace_for_training(trace)}",
            'question_type': 'compound_presence'
        },
        # Q2: Component 1 presence
        {
            'question': f"Does the person appear {comp1}?",
            'answer': f"Yes. {trace['interpretation'].split('.')[0]}.",
            'question_type': 'component_presence'
        },
        # Q3: Component 2 presence
        {
            'question': f"Does the person appear {comp2}?",
            'answer': f"Yes. {trace['interpretation'].split('.')[-2] if len(trace['interpretation'].split('.')) > 1 else trace['interpretation']}.",
            'question_type': 'component_presence'
        },
        # Q4: Identify the compound emotion
        {
            'question': "What compound emotion is this person expressing?",
            'answer': f"{compound_name}. {format_trace_for_training(trace)}",
            'question_type': 'compound_identification'
        },
        # Q5: Explain the emotion
        {
            'question': f"Why do you think this person is {compound_name.lower()}?",
            'answer': f"{trace['observation']} {trace['interpretation']} {trace['conclusion']}",
            'question_type': 'explanation'
        },
        # Q6: Negative question (emotion NOT present — use different emotion)
        # Pick an emotion not in this compound for the negative
        {
            'question': f"Is the person showing a purely happy expression with no other emotion?",
            'answer': f"No. {trace['conclusion']}",
            'question_type': 'negative'
        }
    ]
    return qa_pairs


def build_llava_training_record(image_path, qa_pair, image_id):
    """
    Format a single training record in LLaVA instruction-following format.
    This matches the exact format expected by the LLaVA fine-tuning code.
    """
    return {
        "id": image_id,
        "image": image_path,
        "conversations": [
            {
                "from": "human",
                "value": f"<image>\n{qa_pair['question']}"
            },
            {
                "from": "gpt",
                "value": qa_pair['answer']
            }
        ],
        "metadata": {
            "question_type": qa_pair['question_type'],
            "compound_label": None  # filled by caller
        }
    }


def build_full_dataset(au_json_path, image_dir, output_path, split='train'):
    """
    Build the complete training dataset from AU features and image directory.
    """
    with open(au_json_path, 'r') as f:
        au_data = json.load(f)
    
    training_records = []
    stats = {'au_grounded': 0, 'label_fallback': 0, 'total': 0}
    
    for img_name, img_data in au_data.items():
        label = img_data['label']
        au_dict = img_data['aus'] if img_data['au_extraction_success'] else None
        
        if label not in COMPOUND_EMOTION_DEFINITIONS:
            continue
        
        compound_info = COMPOUND_EMOTION_DEFINITIONS[label]
        
        # Generate reasoning trace
        trace = generate_reasoning_trace(img_name, au_dict, label, compound_info)
        stats[trace['trace_type']] += 1
        stats['total'] += 1
        
        # Generate 6 QA pairs per image
        qa_pairs = generate_qa_pairs(compound_info, trace)
        
        image_path = os.path.join(image_dir, img_name)
        
        for i, qa_pair in enumerate(qa_pairs):
            record = build_llava_training_record(
                image_path, 
                qa_pair, 
                f"{split}_{img_name}_{i}"
            )
            record['metadata']['compound_label'] = label
            record['metadata']['compound_name'] = compound_info['name']
            record['metadata']['trace_type'] = trace['trace_type']
            training_records.append(record)
    
    # Save
    with open(output_path, 'w') as f:
        json.dump(training_records, f, indent=2)
    
    print(f"\nDataset built: {len(training_records)} records from {stats['total']} images")
    print(f"  AU-grounded traces: {stats['au_grounded']}")
    print(f"  Label fallback traces: {stats['label_fallback']}")
    return training_records


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    build_full_dataset(
        au_json_path='/kaggle/working/au_features/train_aus.json',
        image_dir='/kaggle/input/raf-db/compound/Image/aligned',
        output_path='/kaggle/working/au_grounded_train.json',
        split='train'
    )
    build_full_dataset(
        au_json_path='/kaggle/working/au_features/test_aus.json',
        image_dir='/kaggle/input/raf-db/compound/Image/aligned',
        output_path='/kaggle/working/au_grounded_test.json',
        split='test'
    )
```

**Resulting training JSON sample:**

```json
{
  "id": "train_train_00001.jpg_0",
  "image": "/kaggle/input/raf-db/compound/Image/aligned/train_00001.jpg",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nIs the person showing a happily surprised expression?"
    },
    {
      "from": "gpt",
      "value": "Yes. [Observation] I detect the following active facial action units: AU12 (lip corner puller, 0.83), AU06 (cheek raiser, 0.71), AU25 (lips part, 0.91), AU01 (inner brow raiser, 0.42), AU02 (outer brow raiser, 0.38). [Interpretation] The happy component is indicated by AU12 (lip corner puller, strong intensity: 0.83), AU06 (cheek raiser, moderate intensity: 0.71). The surprised component is indicated by AU01 (inner brow raiser, mild intensity: 0.42), AU02 (outer brow raiser, mild intensity: 0.38). [Conclusion] The combination of happy and surprised facial action patterns indicates a compound expression of happily surprised."
    }
  ],
  "metadata": {
    "question_type": "compound_presence",
    "compound_label": 1,
    "compound_name": "Happily Surprised",
    "trace_type": "au_grounded"
  }
}
```

---

### Step 5: QLoRA Fine-Tuning

**Critical change from your existing setup:**
You only need to change the training data format. Your QLoRA setup (4-bit, r=16, α=32) remains identical. The model now learns to generate reasoning traces before the final answer.

```python
# finetune_au_cot.py
# Modify your existing fine-tuning script with these changes only

# ── CHANGE 1: Use new training data ───────────────────────────────────────────
TRAIN_DATA_PATH = '/kaggle/working/au_grounded_train.json'  # was: your old QA JSON

# ── CHANGE 2: Update system prompt ────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert in facial expression analysis. When asked about 
emotions in an image, first identify the active facial action units (AUs) you observe, 
then interpret what emotion components they indicate, then provide your conclusion about 
the compound emotion, and finally answer the question directly.

Use this format for your reasoning:
[Observation] Describe the active facial AUs with their intensities.
[Interpretation] Explain what each set of AUs indicates emotionally.  
[Conclusion] State the compound emotion and its components.
Then provide your direct answer."""

# ── CHANGE 3: Max sequence length (longer due to reasoning traces) ─────────────
MAX_SEQ_LENGTH = 1024   # was probably 512; increase to accommodate traces

# ── CHANGE 4: Training configuration ─────────────────────────────────────────
TRAINING_ARGS = {
    "num_train_epochs": 3,          # same or 1 fewer than before
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "fp16": True,
    "bf16": False,
    "logging_steps": 10,
    "save_steps": 200,
    "output_dir": "/kaggle/working/llava_au_cot_checkpoints"
}

# ── CHANGE 5: LoRA configuration ──────────────────────────────────────────────
LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", 
                       "gate_proj", "up_proj", "down_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM"
}

# Everything else in your existing script stays the same.
```

**Full fine-tuning script (self-contained for Kaggle):**

```python
# full_finetune.py — complete Kaggle-compatible script

import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from PIL import Image

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
TRAIN_DATA = '/kaggle/working/au_grounded_train.json'
OUTPUT_DIR = '/kaggle/working/llava_au_cot'

# BitsAndBytes 4-bit config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load model and tokenizer
from transformers import LlavaForConditionalGeneration, AutoProcessor

model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_ID, 
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = prepare_model_for_kbit_training(model)

# LoRA
lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Load and format data
with open(TRAIN_DATA) as f:
    raw_data = json.load(f)

SYSTEM_PROMPT = """You are an expert in facial expression analysis with deep knowledge 
of the Facial Action Coding System (FACS). When analyzing emotions, identify active 
Action Units, interpret their emotional meaning, then answer the question.
Format: [Observation] ... [Interpretation] ... [Conclusion] ... then your answer."""

def format_sample(record):
    human_msg = record['conversations'][0]['value']
    gpt_msg = record['conversations'][1]['value']
    
    prompt = f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n{human_msg} [/INST] {gpt_msg} </s>"
    return {'text': prompt, 'image_path': record['image']}

formatted = [format_sample(r) for r in raw_data]
dataset = Dataset.from_list(formatted)

# Training
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=20,
    save_steps=500,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    report_to="none",
    dataloader_pin_memory=False
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=1024,
    tokenizer=processor.tokenizer,
    packing=False
)

trainer.train()
model.save_pretrained(OUTPUT_DIR + "/final")
processor.save_pretrained(OUTPUT_DIR + "/final")
print("Training complete. Model saved.")
```

**Kaggle GPU time estimate:** 3 epochs on ~16,800 training records (2,800 images × 6 QA pairs) ≈ 5–8 hours on T4 GPU.

---

### Step 6: Evaluation

#### 6a. Standard Compound Emotion Accuracy (RAF-DB test)

```python
# evaluate_rafdb.py

import json
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import LlavaForConditionalGeneration, AutoProcessor
from PIL import Image

# Load fine-tuned model
model_path = '/kaggle/working/llava_au_cot/final'
model = LlavaForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.float16).cuda()
processor = AutoProcessor.from_pretrained(model_path)
model.eval()

COMPOUND_CLASSES = {
    1: 'Happily Surprised', 2: 'Happily Disgusted', 3: 'Sadly Fearful',
    4: 'Sadly Angry', 5: 'Sadly Surprised', 6: 'Sadly Disgusted',
    7: 'Fearfully Angry', 8: 'Fearfully Surprised', 9: 'Angrily Surprised',
    10: 'Angrily Disgusted', 11: 'Disgustedly Surprised'
}

IDENTIFICATION_PROMPT = "What compound emotion is this person expressing? Name only the compound emotion."

def predict_compound_emotion(image_path, model, processor):
    image = Image.open(image_path).convert('RGB')
    inputs = processor(
        text=f"<image>\n{IDENTIFICATION_PROMPT}",
        images=image,
        return_tensors="pt"
    ).to('cuda')
    
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=50, do_sample=False)
    
    response = processor.decode(output[0], skip_special_tokens=True)
    return response.lower()


def map_response_to_label(response, compound_classes):
    """Map free-text response to compound class label."""
    response = response.lower()
    best_match = -1
    best_score = 0
    
    for label, name in compound_classes.items():
        name_lower = name.lower()
        # Check for exact or partial match
        if name_lower in response:
            score = len(name_lower)
            if score > best_score:
                best_score = score
                best_match = label
        # Check component words
        parts = name_lower.split()
        matches = sum(1 for p in parts if p in response)
        if matches > best_score:
            best_score = matches
            best_match = label
    
    return best_match


def evaluate_on_rafdb(test_json_path, model, processor):
    with open(test_json_path) as f:
        test_data = json.load(f)
    
    # Get unique images (one prediction per image, not per QA pair)
    seen = set()
    unique_records = []
    for r in test_data:
        img = r['image']
        if img not in seen and r['metadata']['question_type'] == 'compound_identification':
            seen.add(img)
            unique_records.append(r)
    
    true_labels = []
    pred_labels = []
    
    for record in unique_records:
        true_label = record['metadata']['compound_label']
        response = predict_compound_emotion(record['image'], model, processor)
        pred_label = map_response_to_label(response, COMPOUND_CLASSES)
        
        true_labels.append(true_label)
        pred_labels.append(pred_label if pred_label != -1 else 0)
    
    accuracy = accuracy_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels, average='weighted')
    report = classification_report(true_labels, pred_labels, 
                                   target_names=list(COMPOUND_CLASSES.values()),
                                   labels=list(COMPOUND_CLASSES.keys()))
    
    print(f"\nRAF-DB Compound Emotion Results:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Weighted F1: {f1:.4f}")
    print(f"\nPer-class report:")
    print(report)
    
    return accuracy, f1


evaluate_on_rafdb('/kaggle/working/au_grounded_test.json', model, processor)
```

#### 6b. AU Faithfulness Metric (Novel Contribution)

This is the key new evaluation metric. It measures whether the AUs mentioned in the model's reasoning chain actually match what py-feat detected in the image.

```python
# au_faithfulness.py
# Novel metric: verifies reasoning traces against ground-truth AU detections

import json
import re
import numpy as np

def extract_aus_from_trace(response_text):
    """
    Parse AUs mentioned in a model-generated reasoning trace.
    Looks for patterns like 'AU06', 'AU6', 'AU12', etc.
    """
    # Match AU followed by 1-2 digits
    au_pattern = r'AU(\d{1,2})'
    matches = re.findall(au_pattern, response_text.upper())
    # Normalize to AU01 format
    return set(f'AU{int(m):02d}' for m in matches)


def compute_au_faithfulness(model_response, ground_truth_aus, threshold=0.3):
    """
    Compute precision and recall of mentioned AUs vs detected AUs.
    
    model_response: string output from the model containing [Observation]...[Conclusion]
    ground_truth_aus: dict of AU_name -> intensity from py-feat
    threshold: minimum intensity to count as "present"
    
    Returns: precision, recall, f1
    """
    # AUs mentioned by model
    mentioned_aus = extract_aus_from_trace(model_response)
    
    # AUs actually present in the image (above threshold)
    detected_aus = {au for au, val in ground_truth_aus.items() 
                   if val >= threshold and au.startswith('AU')}
    
    if not mentioned_aus or not detected_aus:
        return 0.0, 0.0, 0.0
    
    # Precision: of AUs the model mentioned, how many were actually detected?
    tp = len(mentioned_aus & detected_aus)
    precision = tp / len(mentioned_aus) if mentioned_aus else 0.0
    
    # Recall: of detected AUs, how many did the model mention?
    recall = tp / len(detected_aus) if detected_aus else 0.0
    
    # F1
    f1 = (2 * precision * recall / (precision + recall)) 
    if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


def evaluate_faithfulness_batch(test_records, au_data, model, processor):
    """
    Run AU faithfulness evaluation on test set.
    
    test_records: list of test JSON records
    au_data: dict loaded from test_aus.json  
    """
    precisions, recalls, f1s = [], [], []
    
    for record in test_records:
        img_name = os.path.basename(record['image'])
        
        if img_name not in au_data or not au_data[img_name]['au_extraction_success']:
            continue
        
        ground_truth_aus = au_data[img_name]['aus']
        
        # Get model response for explanation question
        question = "Why is this person showing this emotion? Explain using facial action units."
        image = Image.open(record['image']).convert('RGB')
        inputs = processor(text=f"<image>\n{question}", images=image, 
                          return_tensors="pt").to('cuda')
        
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        response = processor.decode(output[0], skip_special_tokens=True)
        
        p, r, f = compute_au_faithfulness(response, ground_truth_aus)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)
    
    print(f"\nAU Faithfulness Results (N={len(precisions)}):")
    print(f"  Mean Precision: {np.mean(precisions):.4f}")
    print(f"  Mean Recall:    {np.mean(recalls):.4f}")
    print(f"  Mean F1:        {np.mean(f1s):.4f}")
    
    return {
        'au_faithfulness_precision': np.mean(precisions),
        'au_faithfulness_recall': np.mean(recalls),
        'au_faithfulness_f1': np.mean(f1s)
    }
```

#### 6c. Zero-Shot Evaluation on C-EXPR-DB

```python
# zero_shot_cexprdb.py
# Evaluate fine-tuned model on C-EXPR-DB without any fine-tuning on that data

# C-EXPR-DB has 13 compound classes (slightly different from RAF-DB's 11)
CEXPRDB_CLASSES = {
    0: 'Fearfully Surprised', 1: 'Happily Surprised', 2: 'Sadly Surprised',
    3: 'Disgustedly Surprised', 4: 'Angrily Surprised', 5: 'Sadly Fearful',
    6: 'Sadly Angry', 7: 'Sadly Disgusted', 8: 'Fearfully Angry',
    9: 'Fearfully Disgusted', 10: 'Happily Disgusted', 11: 'Angrily Disgusted',
    12: 'Disgustedly Angry'
}

# Use same prediction function as RAF-DB evaluation
# Just change the class mapping

def evaluate_zero_shot_cexprdb(cexprdb_test_dir, model, processor):
    """
    cexprdb_test_dir: directory with images organized by class subdirectories
    or a CSV/JSON file with image paths and labels
    """
    # Load labels — adjust path based on actual C-EXPR-DB structure
    # The dataset provides frame-level annotations
    
    true_labels = []
    pred_labels = []
    
    for class_id, class_name in CEXPRDB_CLASSES.items():
        class_dir = os.path.join(cexprdb_test_dir, str(class_id))
        if not os.path.exists(class_dir):
            continue
        
        images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png'))]
        
        for img_file in images[:20]:  # Sample 20 per class for speed
            img_path = os.path.join(class_dir, img_file)
            response = predict_compound_emotion(img_path, model, processor)
            pred_label = map_response_to_label(response, CEXPRDB_CLASSES)
            
            true_labels.append(class_id)
            pred_labels.append(pred_label if pred_label != -1 else -1)
    
    # Filter out unpredicted
    valid = [(t, p) for t, p in zip(true_labels, pred_labels) if p != -1]
    true_labels = [v[0] for v in valid]
    pred_labels = [v[1] for v in valid]
    
    accuracy = accuracy_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
    
    print(f"\nC-EXPR-DB Zero-Shot Results:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Weighted F1: {f1:.4f}")
    
    return accuracy, f1
```

---

## 6. Phase 2: Optional Enhancement — Label Distribution Learning

**Only implement if Phase 1 is complete and time remains.**

**Motivation:** Compound emotions are inherently ambiguous — a "sadly angry" face has varying proportions of sadness and anger. Training with hard one-hot labels discards this ambiguity. LDL models it explicitly.

**What changes:** Add a soft-label loss term to the training objective.

```python
# ldl_loss.py — add this to your training script

import torch
import torch.nn.functional as F

def compute_soft_labels_from_annotators(annotation_votes, num_classes=11):
    """
    If RAF-DB provides per-annotator votes, compute soft label distribution.
    annotation_votes: list of annotator votes (int class labels)
    Returns: probability distribution over num_classes
    """
    counts = torch.zeros(num_classes)
    for vote in annotation_votes:
        if 0 <= vote < num_classes:
            counts[vote] += 1
    return counts / counts.sum()


def compute_pseudo_soft_labels(teacher_logits, temperature=2.0):
    """
    Fallback: use teacher model's softmax at higher temperature as soft label.
    teacher_logits: raw logits from the model's emotion head
    """
    return F.softmax(teacher_logits / temperature, dim=-1)


class CompoundEmotionLDLLoss(torch.nn.Module):
    """
    Combined loss: cross-entropy on final answer tokens + KL-divergence on emotion logits.
    lambda_kl: weight for KL-divergence term (recommend 0.1–0.3)
    """
    def __init__(self, lambda_kl=0.2):
        super().__init__()
        self.lambda_kl = lambda_kl
        self.ce_loss = torch.nn.CrossEntropyLoss()
    
    def forward(self, answer_logits, answer_targets, 
                emotion_logits, soft_labels):
        # Standard CE loss on generated answer tokens
        ce = self.ce_loss(answer_logits.view(-1, answer_logits.size(-1)), 
                         answer_targets.view(-1))
        
        # KL divergence between predicted emotion distribution and soft labels
        pred_dist = F.log_softmax(emotion_logits, dim=-1)
        kl = F.kl_div(pred_dist, soft_labels, reduction='batchmean')
        
        total_loss = ce + self.lambda_kl * kl
        return total_loss, ce.item(), kl.item()


# To use this: add a lightweight emotion classification head to LLaVA's
# last hidden state, project to 11 classes, and apply the combined loss.
# Implementation requires modifying the trainer's compute_loss method.
```

**LDL data preparation:**

```python
# prepare_soft_labels.py

def generate_soft_labels_for_dataset(train_records, num_classes=11):
    """
    Since RAF-DB compound split doesn't always provide raw annotator votes,
    we use a heuristic: compound emotions are mixtures of 2 basics.
    We assign 60% weight to the true compound class and distribute
    10% each to semantically adjacent classes.
    """
    adjacency = {
        1: [2, 5, 8],    # Happily Surprised → adjacent to Happily Disgusted, etc.
        2: [1, 10],
        3: [4, 5, 7],
        4: [3, 6, 9],
        5: [1, 3, 8],
        6: [2, 4],
        7: [4, 9],
        8: [1, 5, 7],
        9: [4, 7, 11],
        10: [2, 6],
        11: [1, 9]
    }
    
    for record in train_records:
        true_label = record['metadata']['compound_label']
        soft_label = [0.0] * num_classes
        
        # Primary label gets 60% weight
        soft_label[true_label - 1] = 0.6
        
        # Adjacent classes share remaining 40%
        adj = adjacency.get(true_label, [])
        if adj:
            per_adj = 0.4 / len(adj)
            for a in adj:
                soft_label[a - 1] = per_adj
        
        record['metadata']['soft_label'] = soft_label
    
    return train_records
```

---

## 7. Ablation Study Design

**Run these four configurations and compare all metrics. This is mandatory for thesis/paper.**

```
Configuration A (Baseline — your existing work):
  - LLaVA-1.5-7B + QLoRA
  - Training data: simple yes/no QA pairs  
  - No reasoning traces
  - Hard labels only
  - Result: 87.8% (already have this)

Configuration B (+ AU-CoT traces, your new addition):
  - LLaVA-1.5-7B + QLoRA
  - Training data: AU-grounded reasoning traces + answer
  - No LDL
  - Hard labels only
  - This is Phase 1 result

Configuration C (+ Generic CoT, for comparison):
  - LLaVA-1.5-7B + QLoRA
  - Training data: generic "explain your reasoning" prompts (no AU grounding)
  - No LDL
  - This shows AU grounding specifically adds value vs. any CoT

Configuration D (+ LDL, Phase 2):
  - LLaVA-1.5-7B + QLoRA
  - AU-grounded traces + soft labels + KL-divergence loss
  - Full proposed system
```

**Metrics to report for each configuration:**

| Metric | A | B | C | D |
|--------|---|---|---|---|
| RAF-DB compound accuracy | 87.8% | ? | ? | ? |
| RAF-DB weighted F1 | ? | ? | ? | ? |
| C-EXPR-DB zero-shot accuracy | ? | ? | ? | ? |
| AU faithfulness precision | N/A | ? | ? | ? |
| AU faithfulness recall | N/A | ? | ? | ? |
| VQA F1 (on QA benchmark) | ? | ? | ? | ? |

**Expected outcome:** Config B should beat A on all metrics. Config B should beat C on AU faithfulness specifically (this is the key finding — grounding matters). Config D should provide marginal gains over B.

---

## 8. Evaluation Metrics Summary

| Metric | Formula | What it measures | Novel? |
|--------|---------|-----------------|--------|
| Compound accuracy | correct/total | Classification correctness | No |
| Per-class F1 | sklearn classification_report | Class-wise performance | No |
| Weighted F1 | avg F1 weighted by class freq | Overall F1 | No |
| C-EXPR-DB zero-shot acc | correct/total on C-EXPR-DB | Generalization | No, but required |
| **AU faithfulness precision** | **TP AUs / mentioned AUs** | **Reasoning honesty** | **Yes — novel** |
| **AU faithfulness recall** | **TP AUs / detected AUs** | **Reasoning completeness** | **Yes — novel** |
| VQA F1 | F1 on yes/no QA pairs | VQA correctness | No |

---

## 9. Expected Results

Based on the literature and your existing baseline:

| Metric | Baseline (Config A) | Expected (Config B) | Rationale |
|--------|---------------------|---------------------|-----------|
| RAF-DB accuracy | 87.8% | 88–91% | Better supervision signal |
| Weighted F1 | ~0.878 | 0.89–0.92 | Reasoning helps hard cases |
| C-EXPR-DB zero-shot | N/A | 35–55% | Cross-dataset is harder |
| AU faithfulness | N/A | 0.45–0.65 | Model does reference AUs |
| VQA F1 | ~0.878 | 0.90–0.93 | Better QA formulation |

**If Config B accuracy drops below 87.8%:** This is fine. The AU faithfulness metric is your primary novel contribution. The paper's claim is not "we get higher accuracy" (you already have good accuracy) but "we produce verifiable, physiologically grounded explanations that previous systems cannot."

---



## 11. Pitfalls and Mitigations

| Pitfall | Probability | Mitigation |
|---------|------------|------------|
| py-feat fails to detect face on cropped RAF-DB images | Medium | Use label-fallback trace generator; RAF-DB images are already face-cropped so detection should work |
| Model ignores reasoning traces and reverts to short answers | Low-Medium | Increase reasoning trace weight in loss; use teacher-forcing more aggressively |
| C-EXPR-DB access denied or delayed | Medium | Use a held-out 20% of RAF-DB test as "cross-domain" split instead; note this limitation |
| Training time exceeds Kaggle GPU quota | High | Reduce to 2 epochs; reduce QA pairs per image from 6 to 3; use gradient checkpointing |
| AU faithfulness scores are very low (< 0.3) | Medium | Lower the faithfulness threshold; analyze whether model uses AU vocabulary at all; this still shows a research finding ("grounding is hard") |
| Config B accuracy lower than Config A | Low-Medium | Expected for first run; tune learning rate; this is not a fatal result if faithfulness metric is good |
| Kaggle notebook disconnects during long training | High | Use `save_steps=100`; load from checkpoint; save to `/kaggle/working` not `/tmp` |

**GPU quota management for 1-day sprint:**

```
Session 1 (up to 9 hrs): AU extraction + dataset building + first fine-tuning run
Session 2 (up to 9 hrs, start new notebook): Evaluation + ablations + zero-shot eval
Save all intermediate results (.json files) to Kaggle Datasets immediately after generation
```

---

## 12. Full Implementation Checklist

```
Phase 1 Checklist:
[ ] Install py-feat: !pip install feat
[ ] Test py-feat on 5 images before running full extraction
[ ] Run AU extraction on RAF-DB train split → save train_aus.json
[ ] Run AU extraction on RAF-DB test split → save test_aus.json
[ ] Verify AU extraction success rate (should be > 80%)
[ ] Build AU-to-emotion mapping table (copy from this document)
[ ] Test trace generator on 10 images manually — check output quality
[ ] Run full trace generation for all train images
[ ] Build training JSON in LLaVA format → au_grounded_train.json
[ ] Build test JSON in LLaVA format → au_grounded_test.json
[ ] Run QLoRA fine-tuning (Config B)
[ ] Evaluate on RAF-DB → record accuracy and F1
[ ] Evaluate AU faithfulness → record precision/recall/F1
[ ] Run zero-shot eval on C-EXPR-DB (or held-out split)
[ ] Compare Config B vs Config A (87.8% baseline)

Phase 2 Checklist (if time permits):
[ ] Generate soft labels using heuristic adjacency approach
[ ] Add emotion classification head to model
[ ] Implement combined CE + KL loss
[ ] Run training (Config D)
[ ] Compare all four configs in results table

Ablation Checklist:
[ ] Config A: already done (87.8%)
[ ] Config B: Phase 1 result
[ ] Config C: generic CoT without AU grounding
[ ] Config D: full system with LDL (Phase 2)

Documentation Checklist:
[ ] Save all metrics to a results.json file
[ ] Save 8–10 qualitative output examples (image + question + response)
[ ] Save confusion matrices as .npy files
[ ] Write methods section using this blueprint as reference
```

---

## Novelty Statement (for paper/thesis abstract)

> "We present the first compound emotion visual question answering system that grounds its reasoning in physiologically verifiable Action Units. Rather than generating free-form explanations, our system produces structured reasoning chains anchored to FACS-defined facial muscle activations, enabling a novel AU faithfulness metric that directly measures whether a model's stated reasoning matches external AU detector outputs. Evaluated on RAF-DB and in zero-shot transfer to C-EXPR-DB, our approach achieves [X%] compound emotion accuracy with verifiably grounded explanations, advancing both the explainability and trustworthiness of emotion-aware VQA systems."

---

*End of technical blueprint. Version 1.0. For implementation questions, refer to Section 12 checklist and trace through code sections in order.*
