import os
import random
import time
from collections import defaultdict

DATA_PATH = "data/movielens/ml-100k/u.data"

# ── Load MovieLens data ────────────────────────────────────────────
def load_movielens(filepath):
    """
    u.data format: user_id  movie_id  rating  timestamp
    We only care about which movies each user rated (not the rating).
    """
    user_movies = defaultdict(set)
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            user_id = int(parts[0])
            movie_id = int(parts[1])
            user_movies[user_id].add(movie_id)
    return user_movies

# ── Exact Jaccard ──────────────────────────────────────────────────
def exact_jaccard(set_a, set_b):
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0

# ── MinHash functions ──────────────────────────────────────────────
def generate_hash_functions(t, m=100003):
    hash_funcs = []
    for _ in range(t):
        a = random.randint(1, m - 1)
        b = random.randint(0, m - 1)
        hash_funcs.append((a, b, m))
    return hash_funcs

def compute_signature(movie_set, hash_funcs):
    """Compute minhash signature for one user's movie set."""
    movie_ints = list(movie_set)
    sig = []
    for (a, b, m) in hash_funcs:
        min_val = min((a * x + b) % m for x in movie_ints)
        sig.append(min_val)
    return sig

def estimate_jaccard_from_sigs(sig_a, sig_b):
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / len(sig_a)

# ── Main ───────────────────────────────────────────────────────────
print("Loading MovieLens data...")
user_movies = load_movielens(DATA_PATH)
users = sorted(user_movies.keys())
print(f"Total users: {len(users)}, Total movies rated: {sum(len(v) for v in user_movies.values())}")

# ── Compute exact Jaccard for all pairs ────────────────────────────
print("\nComputing exact Jaccard for all user pairs (this may take a minute)...")
start = time.time()
exact_similar = set()  # pairs with exact Jaccard >= 0.5

total_pairs = len(users) * (len(users) - 1) // 2
count = 0
exact_scores = {}

for i in range(len(users)):
    for j in range(i + 1, len(users)):
        u = users[i]
        v = users[j]
        sim = exact_jaccard(user_movies[u], user_movies[v])
        exact_scores[(u, v)] = sim
        if sim >= 0.5:
            exact_similar.add((u, v))
    if i % 100 == 0:
        print(f"  Progress: user {i}/{len(users)}...")

elapsed = time.time() - start
print(f"Done in {elapsed:.1f}s")
print(f"Pairs with exact Jaccard >= 0.5: {len(exact_similar)}")
print("These pairs are:")
for pair in sorted(exact_similar):
    print(f"  User {pair[0]} & User {pair[1]} — Jaccard = {exact_scores[pair]:.4f}")

# ── MinHash experiments ────────────────────────────────────────────
t_values = [50, 100, 200]
THRESHOLD = 0.5
NUM_RUNS = 5

print("\n" + "="*60)
print("MinHash Approximate Jaccard — False Positives & Negatives")
print(f"Threshold = {THRESHOLD}, Averaged over {NUM_RUNS} runs")
print("="*60)

for t in t_values:
    fp_list = []
    fn_list = []

    for run in range(NUM_RUNS):
        random.seed(run)  # different seed each run
        hash_funcs = generate_hash_functions(t)

        # Compute signatures for all users
        signatures = {}
        for u in users:
            signatures[u] = compute_signature(user_movies[u], hash_funcs)

        # Find approximate similar pairs
        approx_similar = set()
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                u = users[i]
                v = users[j]
                approx_sim = estimate_jaccard_from_sigs(signatures[u], signatures[v])
                if approx_sim >= THRESHOLD:
                    approx_similar.add((u, v))

        # False positives: approx says similar, exact says not
        fp = len(approx_similar - exact_similar)
        # False negatives: exact says similar, approx missed it
        fn = len(exact_similar - approx_similar)

        fp_list.append(fp)
        fn_list.append(fn)

    avg_fp = sum(fp_list) / NUM_RUNS
    avg_fn = sum(fn_list) / NUM_RUNS
    print(f"\nt = {t}:")
    print(f"  FP per run: {fp_list}  → Average FP = {avg_fp:.1f}")
    print(f"  FN per run: {fn_list}  → Average FN = {avg_fn:.1f}")

