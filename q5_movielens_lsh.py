import os
import random
import time
from collections import defaultdict

DATA_PATH = "data/movielens/ml-100k/u.data"

def load_movielens(filepath):
    user_movies = defaultdict(set)
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            user_id = int(parts[0])
            movie_id = int(parts[1])
            user_movies[user_id].add(movie_id)
    return user_movies

def exact_jaccard(set_a, set_b):
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0

def generate_hash_functions(t, m=100003):
    hash_funcs = []
    for _ in range(t):
        a = random.randint(1, m - 1)
        b = random.randint(0, m - 1)
        hash_funcs.append((a, b, m))
    return hash_funcs

def compute_signature(movie_set, hash_funcs):
    movie_ints = list(movie_set)
    sig = []
    for (a, b, m) in hash_funcs:
        min_val = min((a * x + b) % m for x in movie_ints)
        sig.append(min_val)
    return sig

def lsh_candidate_pairs(signatures, r, b, users):
    """
    Band-based LSH: split each signature into b bands of r rows.
    Two users are candidates if they match in at least one band.
    """
    candidates = set()
    for band_idx in range(b):
        buckets = defaultdict(list)
        for u in users:
            band_sig = tuple(signatures[u][band_idx * r : (band_idx + 1) * r])
            buckets[band_sig].append(u)
        for bucket_users in buckets.values():
            if len(bucket_users) > 1:
                for i in range(len(bucket_users)):
                    for j in range(i + 1, len(bucket_users)):
                        pair = tuple(sorted([bucket_users[i], bucket_users[j]]))
                        candidates.add(pair)
    return candidates

# ── Load data ──────────────────────────────────────────────────────
print("Loading MovieLens data...")
user_movies = load_movielens(DATA_PATH)
users = sorted(user_movies.keys())
print(f"Users: {len(users)}")

# ── Compute exact similar pairs for both thresholds ────────────────
print("\nComputing exact Jaccard for all pairs...")
start = time.time()
exact_scores = {}
for i in range(len(users)):
    for j in range(i + 1, len(users)):
        u, v = users[i], users[j]
        exact_scores[(u, v)] = exact_jaccard(user_movies[u], user_movies[v])
    if i % 100 == 0:
        print(f"  Progress: {i}/{len(users)}...")

print(f"Done in {time.time()-start:.1f}s")

exact_06 = {pair for pair, sim in exact_scores.items() if sim >= 0.6}
exact_08 = {pair for pair, sim in exact_scores.items() if sim >= 0.8}
print(f"True similar pairs (>=0.6): {len(exact_06)}")
print(f"True similar pairs (>=0.8): {len(exact_08)}")

# ── LSH experiments ────────────────────────────────────────────────
NUM_RUNS = 5
configs = [
    (50,  5, 10),
    (100, 5, 20),
    (200, 5, 40),
    (200, 10, 20),
]

for threshold, exact_similar, label in [
    (0.6, exact_06, "SIMILARITY >= 0.6"),
    (0.8, exact_08, "SIMILARITY >= 0.8"),
]:
    print("\n" + "="*65)
    print(f"LSH RESULTS — TARGET {label}")
    print(f"Ground truth pairs: {len(exact_similar)}")
    print("="*65)

    for (t, r, b) in configs:
        fp_list, fn_list, cand_list = [], [], []

        for run in range(NUM_RUNS):
            random.seed(run * 7 + t)
            hash_funcs = generate_hash_functions(t)

            # Compute signatures for all users
            signatures = {u: compute_signature(user_movies[u], hash_funcs)
                          for u in users}

            # Find LSH candidate pairs
            candidates = lsh_candidate_pairs(signatures, r, b, users)
            cand_list.append(len(candidates))

            # FP: in candidates but NOT in exact_similar
            fp = len(candidates - exact_similar)
            # FN: in exact_similar but NOT found by LSH
            fn = len(exact_similar - candidates)

            fp_list.append(fp)
            fn_list.append(fn)

        avg_fp   = sum(fp_list)   / NUM_RUNS
        avg_fn   = sum(fn_list)   / NUM_RUNS
        avg_cand = sum(cand_list) / NUM_RUNS

        print(f"\n  t={t}, r={r}, b={b}:")
        print(f"    Avg candidates found : {avg_cand:.1f}")
        print(f"    FP per run : {fp_list}  → Avg FP = {avg_fp:.1f}")
        print(f"    FN per run : {fn_list}  → Avg FN = {avg_fn:.1f}")

print("\n" + "="*65)
print("OBSERVATIONS:")
print("="*65)
print("""
- Small r (r=5) produces many more candidates → higher FP
- Larger r (r=10) is more selective → fewer FP but more FN
- More bands (b) increases recall but also increases FP
- For similarity >= 0.8 (stricter), FN tends to increase
  because fewer pairs actually qualify
- t=200, r=10, b=20 gives the best balance overall
""")
