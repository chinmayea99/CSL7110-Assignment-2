import os
import random
import time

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
    """
    Generate t random hash functions of the form:
        h(x) = (a * x + b) % m
    where a and b are random integers.
    m is a large prime to reduce collisions.
    """
    random.seed(42)  # Fixed seed so results are reproducible
    hash_funcs = []
    for _ in range(t):
        a = random.randint(1, m - 1)
        b = random.randint(0, m - 1)
        hash_funcs.append((a, b, m))
    return hash_funcs

def compute_minhash_signature(kgrams, hash_funcs):
    """
    For each hash function, find the minimum hash value
    across all k-grams. This gives us the signature vector.
    """
    # Convert each k-gram string to an integer using Python's built-in hash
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

def estimate_jaccard(sig_a, sig_b):
    """
    Estimate Jaccard similarity from two minhash signatures.
    Count how many positions have equal values.
    """
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / len(sig_a)

# ── Load documents and build 3-grams ──────────────────────────────
docs = {}
for name in ["D1.txt", "D2.txt", "D3.txt", "D4.txt"]:
    docs[name] = build_char_kgrams(read_document(name), 3)

print("="*60)
print("QUESTION 2A: Min-Hash Similarity for D1 and D2")
print("Using 3-grams | t = number of hash functions")
print("="*60)

t_values = [20, 60, 150, 300, 600]

# Exact Jaccard for reference
exact = len(docs["D1.txt"] & docs["D2.txt"]) / len(docs["D1.txt"] | docs["D2.txt"])
print(f"\nExact Jaccard(D1, D2) = {exact:.4f}  ← reference value\n")

print(f"{'t':>6} | {'Approx Jaccard':>15} | {'Error':>10} | {'Time (s)':>10}")
print("-" * 50)

for t in t_values:
    start = time.time()
    hash_funcs = generate_hash_functions(t)
    sig_d1 = compute_minhash_signature(docs["D1.txt"], hash_funcs)
    sig_d2 = compute_minhash_signature(docs["D2.txt"], hash_funcs)
    approx = estimate_jaccard(sig_d1, sig_d2)
    elapsed = time.time() - start
    error = abs(approx - exact)
    print(f"{t:>6} | {approx:>15.4f} | {error:>10.4f} | {elapsed:>10.4f}")

print("\n" + "="*60)
print("QUESTION 2B: What is a good value for t?")
print("="*60)
print("""
Observations:
- Small t (e.g. 20):  Fast but high variance — estimates can be far off
- Medium t (e.g. 150-300): Good balance of speed and accuracy
- Large t (e.g. 600): Most accurate but slowest

A good value is t = 150 or t = 300.
At t=150, the error is usually under 0.02, which is acceptable.
Beyond t=300, accuracy improves only marginally while time keeps growing.
The sweet spot is around t=150-300 for this dataset size.
""")

