import os
import pickle
import time
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

# Suppress TensorFlow logging if desired
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except ImportError:
    try:
        import keras
        from keras.models import load_model
        tf = None
    except ImportError:
        tf = None
        load_model = None

# Multi-tiered pad_sequences import for Keras 3, TF 2.x, and pure NumPy fallback
pad_sequences = None
try:
    from keras.utils import pad_sequences
except (ImportError, AttributeError):
    try:
        from tensorflow.keras.utils import pad_sequences  # pyrefly: ignore [missing-import]
    except (ImportError, AttributeError):
        try:
            from tensorflow.keras.preprocessing.sequence import pad_sequences  # pyrefly: ignore [missing-import]
        except (ImportError, AttributeError):
            pad_sequences = None

def pad_sequences_numpy(sequences, maxlen=120, dtype="int32", padding="post", truncating="post", value=0):
    """Pure NumPy fallback for sequence padding supporting post/pre padding and truncating."""
    num_samples = len(sequences)
    padded = np.full((num_samples, maxlen), value, dtype=dtype)
    for i, seq in enumerate(sequences):
        if not seq:
            continue
        if truncating == "post":
            trunc = seq[:maxlen]
        else:
            trunc = seq[-maxlen:]
        if padding == "post":
            padded[i, :len(trunc)] = trunc
        else:
            padded[i, -len(trunc):] = trunc
    return padded

if pad_sequences is None:
    pad_sequences = pad_sequences_numpy

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "ag_news_model.keras"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.pkl"

CLASS_MAPPING = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

CATEGORY_ICONS = {
    "World": "🌍",
    "Sports": "⚽",
    "Business": "💼",
    "Sci/Tech": "🚀"
}

CATEGORY_COLORS = {
    "World": "#3b82f6",     # Blue
    "Sports": "#10b981",    # Emerald green
    "Business": "#f59e0b",  # Amber
    "Sci/Tech": "#8b5cf6"   # Purple
}

class ModelService:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        tokenizer_path: Path = TOKENIZER_PATH,
        max_length: int = 120,
        zero_shot_model: str = "typeform/distilbert-base-uncased-mnli"
    ):
        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_length = max_length
        self.zero_shot_model_name = zero_shot_model
        
        self.bilstm_model = None
        self.tokenizer = None
        self.zero_shot_pipeline = None
        self.candidate_labels = ["World", "Sports", "Business", "Sci/Tech"]
        
        self._load_bilstm_assets()
        self._init_transformer_pipeline()

    def _load_bilstm_assets(self):
        """Loads the trained Keras Bi-LSTM model and Tokenizer."""
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model file not found at: {self.model_path}")
            if not self.tokenizer_path.exists():
                raise FileNotFoundError(f"Tokenizer file not found at: {self.tokenizer_path}")

            print(f"[*] Loading Bi-LSTM model from {self.model_path}...")
            self.bilstm_model = load_model(str(self.model_path))
            
            print(f"[*] Loading Tokenizer from {self.tokenizer_path}...")
            with open(self.tokenizer_path, "rb") as handle:
                self.tokenizer = pickle.load(handle)
            print("[+] Bi-LSTM assets loaded successfully.")
        except Exception as e:
            print(f"[!] Error loading Bi-LSTM assets: {e}")
            self.bilstm_model = None
            self.tokenizer = None

    def _init_transformer_pipeline(self):
        """Initializes the HuggingFace zero-shot classification pipeline."""
        try:
            if pipeline is None:
                print("[!] Transformers library is not available. Skipping Zero-Shot pipeline initialization.")
                return
            
            print(f"[*] Initializing HuggingFace Zero-Shot pipeline ({self.zero_shot_model_name})...")
            self.zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model=self.zero_shot_model_name
            )
            print("[+] Zero-Shot Transformer pipeline loaded successfully.")
        except Exception as e:
            print(f"[!] Error initializing Zero-Shot pipeline: {e}")
            self.zero_shot_pipeline = None

    def predict_bilstm(self, text: str) -> Dict[str, Any]:
        """Runs inference using the Bi-LSTM model."""
        if not self.bilstm_model or not self.tokenizer:
            raise RuntimeError("Bi-LSTM model or tokenizer is not loaded.")

        start_time = time.perf_counter()
        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(
            seq,
            maxlen=self.max_length,
            padding="post",
            truncating="post"
        )
        
        # Shape: (1, 4)
        pred_probs = self.bilstm_model.predict(padded, verbose=0)[0]
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        class_idx = int(np.argmax(pred_probs))
        predicted_category = CLASS_MAPPING.get(class_idx, f"Class {class_idx}")
        confidence = float(pred_probs[class_idx])

        probabilities = {
            CLASS_MAPPING[i]: round(float(pred_probs[i]) * 100, 2)
            for i in range(len(pred_probs))
        }

        return {
            "model_type": "Bi-LSTM (TensorFlow/Keras)",
            "predicted_category": predicted_category,
            "category_icon": CATEGORY_ICONS.get(predicted_category, "📰"),
            "category_color": CATEGORY_COLORS.get(predicted_category, "#3b82f6"),
            "confidence_percentage": round(confidence * 100, 2),
            "probabilities": probabilities,
            "latency_ms": round(elapsed_ms, 2)
        }

    def predict_transformer(self, text: str) -> Dict[str, Any]:
        """Runs inference using the HuggingFace Zero-Shot Transformer pipeline."""
        if not self.zero_shot_pipeline:
            # Fallback if transformers isn't ready or failed to load
            return {
                "model_type": f"Zero-Shot Transformer ({self.zero_shot_model_name})",
                "status": "unavailable",
                "predicted_category": "N/A",
                "category_icon": "❓",
                "category_color": "#9ca3af",
                "confidence_percentage": 0.0,
                "probabilities": {label: 0.0 for label in self.candidate_labels},
                "latency_ms": 0.0,
                "error": "Transformer pipeline is initializing or unavailable."
            }

        start_time = time.perf_counter()
        result = self.zero_shot_pipeline(text, candidate_labels=self.candidate_labels)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        labels = result["labels"]
        scores = result["scores"]

        predicted_category = labels[0]
        confidence = scores[0]

        probabilities = {
            label: round(score * 100, 2)
            for label, score in zip(labels, scores)
        }
        
        # Ensure ordered as World, Sports, Business, Sci/Tech
        ordered_probabilities = {
            cat: probabilities.get(cat, 0.0)
            for cat in self.candidate_labels
        }

        return {
            "model_type": f"Zero-Shot Transformer (DistilBERT MNLI)",
            "status": "success",
            "predicted_category": predicted_category,
            "category_icon": CATEGORY_ICONS.get(predicted_category, "📰"),
            "category_color": CATEGORY_COLORS.get(predicted_category, "#8b5cf6"),
            "confidence_percentage": round(confidence * 100, 2),
            "probabilities": ordered_probabilities,
            "latency_ms": round(elapsed_ms, 2)
        }

    def classify(self, text: str) -> Dict[str, Any]:
        """Performs comparative classification across both Bi-LSTM and Transformer."""
        start_time = time.perf_counter()
        
        bilstm_res = self.predict_bilstm(text)
        transformer_res = self.predict_transformer(text)
        
        total_time_ms = (time.perf_counter() - start_time) * 1000

        agreement = (bilstm_res["predicted_category"] == transformer_res.get("predicted_category"))

        return {
            "text": text,
            "bilstm": bilstm_res,
            "transformer": transformer_res,
            "agreement": agreement,
            "total_latency_ms": round(total_time_ms, 2)
        }


# Global singleton instance
_model_service_instance: Optional[ModelService] = None

def get_model_service() -> ModelService:
    global _model_service_instance
    if _model_service_instance is None:
        _model_service_instance = ModelService()
    return _model_service_instance
