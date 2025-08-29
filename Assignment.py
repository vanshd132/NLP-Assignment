import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import re

# -------------------------------
# (b) Distinct words extractor
# -------------------------------
def get_distinct_words(corpus):
    tokens = re.findall(r"\b\w+\b", corpus.lower())  # tokenize
    vocab = sorted(set(tokens))
    return tokens, vocab

# -------------------------------
# (c) Co-occurrence matrix
# -------------------------------
def build_cooccurrence_matrix(tokens, vocab, window_size=4):
    vocab_index = {word: i for i, word in enumerate(vocab)}
    co_matrix = np.zeros((len(vocab), len(vocab)), dtype=np.int32)
    
    for i, word in enumerate(tokens):
        word_idx = vocab_index[word]
        start = max(i - window_size, 0)
        end = min(i + window_size + 1, len(tokens))
        
        for j in range(start, end):
            if i != j:
                context_word = tokens[j]
                context_idx = vocab_index[context_word]
                co_matrix[word_idx][context_idx] += 1
    return co_matrix

# -------------------------------
# (d) Dimensionality reduction
# -------------------------------
def reduce_dimensions(matrix, k=2):
    pca = PCA(n_components=k)
    reduced = pca.fit_transform(matrix)
    return reduced

# -------------------------------
# (e) Plot embeddings
# -------------------------------
def plot_embeddings(embeddings, vocab, num_words=50):
    plt.figure(figsize=(12, 12))
    for i, word in enumerate(vocab[:num_words]):  # plot only first N words
        x, y = embeddings[i, 0], embeddings[i, 1]
        plt.scatter(x, y)
        plt.text(x+0.01, y+0.01, word, fontsize=9)
    plt.title("2D Word Embeddings from Co-occurrence Matrix")
    plt.show()

# -------------------------------
# (a) Main: Custom larger corpus
# -------------------------------
if __name__ == "__main__":
    corpus = """
    Technology is rapidly changing the way we live and work. 
    Artificial intelligence and machine learning are now at the core of modern innovations. 
    Companies around the world are investing heavily in research and development to build smarter systems. 
    Healthcare is seeing a revolution with AI-driven diagnostics and robotics-assisted surgery. 
    In the field of education, online platforms are transforming how students learn new skills. 
    Climate change and renewable energy are becoming central topics of discussion among world leaders. 
    Nations are focusing on sustainable development, green technologies, and reducing carbon emissions. 
    Meanwhile, space exploration is advancing with new missions to Mars, the Moon, and beyond. 
    Scientists believe that international collaboration is essential for solving global challenges. 
    The future will likely be shaped by a balance between technological progress and ethical responsibility.
    """

    # Step 1: Distinct words
    tokens, vocab = get_distinct_words(corpus)
    print(f"Total tokens: {len(tokens)} | Vocabulary size: {len(vocab)}")
    
    # Step 2: Build co-occurrence matrix
    co_matrix = build_cooccurrence_matrix(tokens, vocab, window_size=4)
    
    # Step 3: Reduce dimensions
    embeddings = reduce_dimensions(co_matrix, k=2)
    
    # Step 4: Plot embeddings for first 50 words
    plot_embeddings(embeddings, vocab, num_words=50)
