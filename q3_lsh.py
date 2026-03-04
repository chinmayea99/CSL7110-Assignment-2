import os
import random

DATA_PATH = "data/minhash/minhash"

def read_document(filename):
    filepath = os.path.join(DATA_PATH, filename)
    with open(filepath, 'r') as f:
        text = f.read().lower()
    return text

def build_char_kgrams(text, k):
    grams = set()
    for i in range(len(text) - k + 1):
        grams.add(text[i : i + k])
    return grams

def generate_hash_functions(t, m=100003):
    random.seed(42)
    hash_funcs = []
    for _ in range(t):
        a = random.randint(1, m - 1)
        b = random.randint(0, m - 1)
        hash_funcs.append((a, b, m))
    return hash_funcs

def compute_minhash_signature(kgrams, hash_funcs):
    kgram_ints = [abs(hash(gram)) for gram in kgrams]
    signature = []
    for (a, b, m) in hash_funcs:
        min_val = float('inf')
        for val in kgram_ints:
            h = (a * val + b) % m
            if h < min_val:
                min_val = h
        signature.append(min_val)
    return signature

def s_curve(s, r, b):
    """
    Probability that two documents with Jaccard similarity s
    become a candidate pair under LSH with r rows and b bands.
    f(s) = 1 - (1 - s^r)^b
    """
    return 1 - (1 - s**r)**b

def find_best_rb(t=160, tau=0.7):
    """
    Try all valid (r, b) pairs where r * b = t.
    Pick the one whose threshold (1/b)^(1/r) is closest to tau,
    and also gives a steep S-curve at tau.
    """
    best = None
    best_diff = float('inf')
    print(f"\nSearching best (r, b) for t={t}, tau={tau}:")
    print(f"{'r':>5} {'b':>5} {'threshold':>12} {'f(tau)':>10} {'f(0.5)':>10}")
    print("-" * 50)
    for r in range(1, t + 1):
        if t % r == 0:
            b = t // r
            threshold = (1 / b) ** (1 / r)
            f_tau = s_curve(tau, r, b)
            f_low = s_curve(0.5, r, b)
            diff = abs(threshold - tau)
            print(f"{r:>5} {b:>5} {threshold:>12.4f} {f_tau:>10.4f} {f_low:>10.4f}")
            if diff < best_diff:
                best_diff = diff
                best = (r, b, threshold)
    return best

def lsh_candidate_pairs(signatures, r, b, doc_names):
    """
    Split signature matrix into b bands of r rows each.
    Two documents are candidate pairs if they hash to the
    same bucket in at least one band.
    """
    candidates = set()
    n = len(doc_names)

    for band_idx in range(b):
        # Extract the r rows for this band
        buckets = {}
        for i, name in enumerate(doc_names):
            band_sig = tuple(signatures[name][band_idx * r : (band_idx + 1) * r])
            if band_sig not in buckets:
                buckets[band_sig] = []
            buckets[band_sig].append(name)

        # Any bucket with 2+ docs = candidate pair
        for bucket_docs in buckets.values():
            if len(bucket_docs) > 1:
                for i in range(len(bucket_docs)):
                    for j in range(i + 1, len(bucket_docs)):
                        pair = tuple(sorted([bucket_docs[i], bucket_docs[j]]))
                        candidates.add(pair)

    return candidates

def exact_jaccard(set_a, set_b):
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0

# ── Setup ──────────────────────────────────────────────────────────
T = 160
TAU = 0.7
doc_names = ["D1.txt", "D2.txt", "D3.txt", "D4.txt"]

docs_kgrams = {}
for name in doc_names:
    docs_kgrams[name] = build_char_kgrams(read_document(name), 3)

hash_funcs = generate_hash_functions(T)
signatures = {}
for name in doc_names:
    signatures[name] = compute_minhash_signature(docs_kgrams[name], hash_funcs)

# ── Question 3A: Find best r and b ────────────────────────────────
print("=" * 60)
print("QUESTION 3A: Finding best r and b for t=160, tau=0.7")
print("=" * 60)

best_r, best_b, best_threshold = find_best_rb(T, TAU)
print(f"\nBest choice: r = {best_r}, b = {best_b}")
print(f"Threshold   = {best_threshold:.4f}  (closest to tau = {TAU})")
print(f"f(tau=0.7)  = {s_curve(TAU, best_r, best_b):.4f}  (want this HIGH)")
print(f"f(0.5)      = {s_curve(0.5, best_r, best_b):.4f}   (want this LOW)")

# ── Question 3B: Probability of each pair being a candidate ───────
print("\n" + "=" * 60)
print("QUESTION 3B: Probability of each pair having similarity > tau")
print(f"Using r={best_r}, b={best_b}")
print("=" * 60)

print(f"\n{'Pair':>12} | {'Exact Jaccard':>14} | {'P(candidate)':>13} | {'Above tau?':>10}")
print("-" * 58)

for i in range(len(doc_names)):
    for j in range(i + 1, len(doc_names)):
        da = doc_names[i]
        db = doc_names[j]
        sim = exact_jaccard(docs_kgrams[da], docs_kgrams[db])
        prob = s_curve(sim, best_r, best_b)
        above = "YES" if sim >= TAU else "NO"
        pair_label = f"({da[:-4]},{db[:-4]})"
        print(f"{pair_label:>12} | {sim:>14.4f} | {prob:>13.4f} | {above:>10}")

# ── LSH candidate pairs ───────────────────────────────────────────
print("\n" + "=" * 60)
print("LSH Candidate Pairs Found:")
print("=" * 60)
candidates = lsh_candidate_pairs(signatures, best_r, best_b, doc_names)
if candidates:
    for pair in sorted(candidates):
        sim = exact_jaccard(docs_kgrams[pair[0]], docs_kgrams[pair[1]])
        print(f"  {pair[0][:-4]} & {pair[1][:-4]} — Exact Jaccard = {sim:.4f}")
else:
    print("  No candidate pairs found.")

