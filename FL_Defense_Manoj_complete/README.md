# Lightweight Adaptive Trust-Based Poisoning Defense Framework
## For Federated IoT Networks

> **IEEE Research Paper — Working Prototype Implementation**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13+-orange.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Team
| Name | College |
|------|---------|
| **Manoj M** | Meenakshi College of Engineering |
| **K.P.V. Pinkey Roshan** | Meenakshi College of Engineering |
| **Subha Sree V** | Meenakshi College of Engineering |
| **Vasanth Ram R** | Meenakshi College of Engineering |

**Department:** ECE, Anna University, Chennai, Tamil Nadu, India

---

## What This Project Does

Federated Learning (FL) lets IoT devices collaboratively train AI models **without sharing raw data**. But attackers can inject **poisoning attacks** to destroy the global AI model.

This framework defends using **4 synergistic modules**:

```
IoT Clients Train → Send Updates → SERVER DEFENSE PIPELINE
                                         |
                              Module 1: Trust Engine
                              (Score every client 0.0 - 1.0)
                                         |
                              Module 2: Energy Selector
                              (Only high-trust + charged devices)
                                         |
                              Module 3: Robust Aggregation
                              (Cosine filter + Trimmed Mean)
                                         |
                              Module 4: Self-Healing Rollback
                              (Auto-restore if attack sneaks through)
                                         |
                              Safe Global Model Update
```

---

## Project Structure

```
FL_Defense_Manoj/
│
├── main.py                      ← RUN THIS FILE
├── requirements.txt             ← Libraries needed
├── RUN_ME.bat                   ← Windows one-click runner
│
├── src/
│   ├── trust_engine.py          ← Module 1: Dynamic Trust Scores
│   ├── energy_selector.py       ← Module 2: Battery-Aware Selection
│   ├── robust_aggregator.py     ← Module 3: Cosine + Trimmed Mean
│   └── rollback_recovery.py     ← Module 4: Self-Healing Recovery
│
└── results/
    └── accuracy_comparison.png  ← Output graph (generated after run)
```

---

## How to Run (3 Simple Steps)

### Step 1 — Install Libraries
```bash
pip install torch torchvision numpy matplotlib
```

### Step 2 — Run Simulation
```bash
python main.py
```

### Step 3 — View Results
- Terminal shows round-by-round logs
- Open `results/accuracy_comparison.png` for the graph

**Windows users:** Just double-click `RUN_ME.bat`

---

## Key Formulas (from Paper)

**Module 1 — Trust Score Update:**
```
T(i,r) = α·T(i,r−1) + (1−α)·P(i,r)
```

**Module 2 — Energy-Aware Selection Score:**
```
S(i,r) = β·T(i,r) + (1−β)·E(i,r)
```

**Module 3 — Cosine Similarity Filter:**
```
sim(ui, G) = (ui · G) / (||ui|| × ||G||)
```

**Module 3 — Trimmed Mean Aggregation:**
```
Average of middle (n − 2k) values per parameter dimension
```

---

## Simulation Results

| Metric | Without Defense | With Defense |
|--------|:--------------:|:------------:|
| Final Accuracy | ~10% (poisoned) | ~42% (defended) |
| Malicious clients caught | 0 / 2 | **2 / 2** |
| Attack detection method | None | Cosine similarity |
| Model recovery | None | **Auto rollback** |
| Rollback events | N/A | Auto-triggered |

**Key novelty:** Self-Healing Rollback Recovery — capability absent from
FedAvg, Krum, FLTrust, and all existing baselines.

---

## What Happens During Simulation

```
Round 1-3 : Normal training, all clients honest
Round 4+  : Clients 3 & 4 start injecting poisoned updates
            → cosine similarity = -1.000 (exact opposite direction)
            → REJECTED immediately every round
            → Trust scores drop → Eventually permanently blocked
            → If attack sneaks through → Auto rollback fires
```

---

## Real-World Applications

| Domain | Use Case |
|--------|----------|
| Healthcare IoT | Protect diagnostic AI models |
| Smart Grids | Prevent unsafe power system states |
| Autonomous Vehicles | Stop traffic signal misclassification |
| Industrial IoT | Secure factory automation AI |

---

## Comparison with Existing Work

| Method | Trust | Energy | Self-Heal | Lightweight | Blockchain |
|--------|:-----:|:------:|:---------:|:-----------:|:----------:|
| FedAvg | No | No | No | Yes | No |
| Krum | No | No | No | Yes | No |
| FLTrust | Partial | No | No | Moderate | No |
| BC+Repute | Yes | No | No | Low | Yes |
| **Ours** | **Yes** | **Yes** | **Yes** | **Yes** | Optional |

---

## License

MIT License — Free for academic and research use.

---

*Paper submitted to IEEE | Dept. of ECE, Meenakshi College of Engineering, Anna University, Chennai*
