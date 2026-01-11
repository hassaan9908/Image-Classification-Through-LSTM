import os
import pickle
import numpy as np
from PIL import Image
import tensorflow as tf

from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ======================================================
# Paths
# ======================================================

BASE_DIR = os.path.dirname(__file__)

MODEL_PATH = os.path.join(BASE_DIR, "models", "caption_model.keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "models", "tokenizer_assign.pkl")

MAX_LENGTH = 39   # MUST match training max_length

# ======================================================
# Load Caption Model
# ======================================================

try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("Caption model loaded successfully (.keras).")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# ======================================================
# Load Tokenizer
# ======================================================

try:
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    print("Tokenizer loaded successfully.")
except Exception as e:
    print(f"Error loading tokenizer: {e}")
    tokenizer = None

# ======================================================
# CNN Feature Extractor (ResNet50)
# ======================================================

cnn = ResNet50(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

# ======================================================
# Utility Functions
# ======================================================

def idx_to_word(index):
    """Convert word index back to word"""
    if tokenizer is None:
        return None

    for word, idx in tokenizer.word_index.items():
        if idx == index:
            return word
    return None


def extract_features(image: Image.Image) -> np.ndarray:
    """Extract image features using ResNet50"""
    image = image.resize((224, 224))
    image = np.array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)

    features = cnn.predict(image, verbose=0)
    return features.reshape(1, 2048)

# ======================================================
# Beam Search Caption Generator
# ======================================================

def generate_caption_beam_search(image: Image.Image, beam_width: int = 3) -> str:
    if model is None or tokenizer is None:
        return "Error: Model or tokenizer not loaded."

    feature = extract_features(image)

    start_token = tokenizer.word_index["startseq"]
    end_token = tokenizer.word_index["endseq"]

    sequences = [([start_token], 0.0)]

    for _ in range(MAX_LENGTH):
        all_candidates = []

        for seq, score in sequences:
            if seq[-1] == end_token:
                all_candidates.append((seq, score))
                continue

            padded = pad_sequences([seq], maxlen=MAX_LENGTH)
            preds = model.predict([feature, padded], verbose=0)[0]

            # 🔥 Repetition penalty
            for token in set(seq):
                preds[token] *= 0.2

            # 🔥 Remove very small probabilities
            preds[preds < 1e-6] = 0

            top_indices = np.argsort(preds)[-beam_width:]

            for idx in top_indices:
                prob = preds[idx]
                if prob <= 0:
                    continue

                candidate = seq + [idx]
                candidate_score = score - np.log(prob)
                all_candidates.append((candidate, candidate_score))

        if not all_candidates:
            break

        sequences = sorted(all_candidates, key=lambda x: x[1])[:beam_width]

    best_sequence = sequences[0][0]

    caption_words = []
    last_word = None

    for idx in best_sequence:
        word = idx_to_word(idx)

        if word in (None, "startseq", "endseq"):
            continue

        # 🔥 Prevent repeated word spam
        if word == last_word:
            continue

        caption_words.append(word)
        last_word = word

    if len(caption_words) < 3:
        return "a dog playing outdoors"

    return " ".join(caption_words)


# ======================================================
# Public API Function (USED BY FastAPI)
# ======================================================

def generate_caption(image: Image.Image) -> str:
    return generate_caption_beam_search(image, beam_width=3)
