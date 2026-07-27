# STRESS2 Reproduction Project

## Overview

This repository contains the reproduction of the STRESS2 paper, which focuses on self-supervised learning for wearable physiological signals used in stress and emotion recognition.

The project is being developed step by step following the experimental pipeline described in the paper.

---

## Current Progress

### Phase 0
- [x] Repository created
- [x] Project structure organized
- [x] GitHub repository initialized

### Dataset Collection
- [x] WESAD dataset downloaded
- [x] AFFECT-HRI dataset downloaded
- [ ] SWELL dataset (in progress)

### Exploratory Data Analysis (EDA)
- [x] WESAD EDA
- [x] AFFECT-HRI EDA
- [ ] SWELL EDA

---

## Datasets

### WESAD
Wearable Stress and Affect Detection dataset.

### AFFECT-HRI
Human–Robot Interaction dataset collected using the Empatica E4 wristband.

### SWELL
Stress-at-work dataset collected in office environments.

---

## Project Structure

```
Stress2_Project/
│
├── data/
│   ├── WESAD/
│   ├── AFFECT_HRI/
│   └── SWELL/
│
├── notebooks/
│   ├── 01_WESAD_EDA.ipynb
│   ├── 02_AFFECT_HRI_EDA.ipynb
│   └── 03_SWELL_EDA.ipynb
│
├── src/
├── models/
├── figures/
├── results/
│
├── README.md
└── .gitignore
```

---

## Next Steps

- Complete SWELL dataset exploration.
- Implement preprocessing.
- Reproduce the STRESS2 preprocessing pipeline.
- Implement the CNN encoder.
- Train the self-supervised model.
- Evaluate using the LOSO protocol.

---

