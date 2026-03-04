import os

# Path to the document files
DATA_PATH = "data/minhash/minhash"

def read_document(filename):
    """Read and return the text content of a document."""
    filepath = os.path.join(DATA_PATH, filename)
    with open(filepath, 'r') as f:
        text = f.read().lower()
    return text

def build_char_kgrams(text, k):
    """
    Build character-level k-grams from text.
    Space counts as a valid character.
    Duplicates are ignored — we return a set.
    """
    grams = set()
    for i in range(len(text) - k + 1):
        gram = text[i : i + k]
        grams.add(gram)
    return grams

def build_word_kgrams(text, k):
    """
    Build word-level k-grams from text.
    Duplicates are ignored — we return a set.
    """
    words = text.split()
    grams = set()
    for i in range(len(words) - k + 1):
        gram = tuple(words[i : i + k])
        grams.add(gram)
    return grams

def jaccard_similarity(set_a, set_b):
    """
    Compute exact Jaccard similarity between two sets.
    Jaccard = |A ∩ B| / |A ∪ B|
    """
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return intersection / union

# Load all 4 documents
docs = {}
for name in ["D1.txt", "D2.txt", "D3.txt", "D4.txt"]:
    docs[name] = read_document(name)
    print(f"Loaded {name} — {len(docs[name])} characters")

print("\n" + "="*60)
print("QUESTION 1A: Building k-Grams for all documents")
print("="*60)

# Build all three types of k-grams for each document
kgrams = {}
for name, text in docs.items():
    kgrams[name] = {
        "char_2gram": build_char_kgrams(text, 2),
        "char_3gram": build_char_kgrams(text, 3),
        "word_2gram": build_word_kgrams(text, 2),
    }
    print(f"\n{name}:")
    print(f"  Unique char 2-grams : {len(kgrams[name]['char_2gram'])}")
    print(f"  Unique char 3-grams : {len(kgrams[name]['char_3gram'])}")
    print(f"  Unique word 2-grams : {len(kgrams[name]['word_2gram'])}")

print("\n" + "="*60)
print("QUESTION 1B: Jaccard Similarity between all document pairs")
print("="*60)

doc_names = ["D1.txt", "D2.txt", "D3.txt", "D4.txt"]
gram_types = ["char_2gram", "char_3gram", "word_2gram"]
gram_labels = ["Char 2-gram", "Char 3-gram", "Word 2-gram"]

for gram_type, gram_label in zip(gram_types, gram_labels):
    print(f"\n--- {gram_label} Jaccard Similarities ---")
    for i in range(len(doc_names)):
        for j in range(i + 1, len(doc_names)):
            doc_a = doc_names[i]
            doc_b = doc_names[j]
            sim = jaccard_similarity(kgrams[doc_a][gram_type], kgrams[doc_b][gram_type])
            print(f"  J({doc_a[:-4]}, {doc_b[:-4]}) = {sim:.4f}")

