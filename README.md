# CSL7110 Assignment 2 — Min-Hashing and LSH

**Name:** Chinmaye A
**Roll Number:** M25DE1027
**Course:** CSL7110 Machine Learning With Big Data

---

## Overview

This assignment implements Min-Hashing and Locality Sensitive Hashing (LSH) from scratch in Python, applied to both small text documents and the MovieLens 100K dataset.

---

## Repository Structure
```
CSL7110-Assignment-2/
│
├── data/
│   ├── minhash/
│   │   └── minhash/
│   │       ├── D1.txt          # Apple / Tim Cook article (version 1)
│   │       ├── D2.txt          # Apple / Tim Cook article (version 2)
│   │       ├── D3.txt          # Apple / Tim Cook article (version 3)
│   │       └── D4.txt          # Trump / Davos article
│   │
│   └── movielens/
│       └── ml-100k/
│           ├── u.data          # User-movie ratings (100,000 ratings)
│           ├── u.item          # Movie metadata
│           ├── u.user          # User metadata
│           └── README          # Original MovieLens readme
│
├── q1_kgrams.py                # Question 1: k-Gram construction + Jaccard similarity
├── q2_minhash.py               # Question 2: MinHash signatures + approximate Jaccard
├── q3_lsh.py                   # Question 3: LSH with S-curve analysis
├── q4_movielens_minhash.py     # Question 4: MinHash on MovieLens (FP/FN analysis)
├── q5_movielens_lsh.py         # Question 5: LSH on MovieLens (FP/FN analysis)
└── README.md
```

---

## Questions Summary

| # | Topic | File |
|---|-------|------|
| Q1 | k-Gram construction (char 2/3-grams, word 2-grams) + Jaccard similarity | `q1_kgrams.py` |
| Q2 | MinHash signatures, approximate Jaccard, best t analysis | `q2_minhash.py` |
| Q3 | LSH S-curve, optimal r & b for tau=0.7, candidate pair probabilities | `q3_lsh.py` |
| Q4 | MinHash on MovieLens 100K, FP/FN for t=50,100,200 | `q4_movielens_minhash.py` |
| Q5 | LSH on MovieLens, FP/FN for similarity thresholds 0.6 and 0.8 | `q5_movielens_lsh.py` |

---

## How to Run

### Requirements
```bash
pip install numpy pandas --break-system-packages
```

### Run each question
```bash
python3 q1_kgrams.py
python3 q2_minhash.py
python3 q3_lsh.py
python3 q4_movielens_minhash.py   # takes ~5 mins
python3 q5_movielens_lsh.py       # takes ~10 mins
```

---

## Dataset

- **Text documents (D1–D4):** Provided in `data/minhash/minhash/`. All lowercase, max 27 unique characters (a–z + space).
- **MovieLens 100K:** 943 users, 1682 movies, 100,000 ratings. Download from [grouplens.org](http://www.grouplens.org/node/73). Only the set of rated movies per user is used (ratings ignored).

---

## Key Results

### Q1 — Jaccard Similarity (3-grams)
| Pair | Jaccard |
|------|---------|
| D1 & D2 | 0.9780 |
| D1 & D3 | 0.5804 |
| D3 & D4 | 0.3121 |

### Q2 — MinHash (D1 vs D2, 3-grams)
| t | Approx Jaccard | Error |
|---|---------------|-------|
| 20 | 1.0000 | 0.022 |
| 150 | 0.9800 | 0.002 |
| 300 | 0.9767 | 0.001 |

Best t = **150–300** (good accuracy, reasonable speed)

### Q3 — LSH (t=160, tau=0.7)
Best parameters: **r=8, b=20** → threshold = 0.6877 ≈ tau

### Q4 — MinHash on MovieLens (threshold=0.5)
| t | Avg FP | Avg FN |
|---|--------|--------|
| 50 | 183.8 | 1.2 |
| 100 | 40.4 | 2.0 |
| 200 | 10.8 | 1.6 |

### Q5 — LSH on MovieLens (threshold=0.6)
| Config | Avg FP | Avg FN |
|--------|--------|--------|
| t=50, r=5, b=10 | 497.6 | 0.0 |
| t=200, r=10, b=20 | 3.8 | 1.4 |

Best config: **t=200, r=10, b=20**

---

## Implementation Notes

- Hash functions use the form `h(x) = (a*x + b) mod m` where `m = 100,003`
- All experiments averaged over **5 independent runs** with different random seeds
- No external MinHash libraries used — implemented from scratch
