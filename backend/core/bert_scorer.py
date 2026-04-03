# core/bert_scorer.py
# Loads slop-detector-bert by merging LoRA weights directly into BERT.
# Key findings from adapter_config.json:
#   - lora_alpha=16, r=16, scaling=1.0
#   - modules_to_save=["classifier"] — saved with different key format
#   - LABEL_0 = AI, LABEL_1 = Human (inverted from model card)

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from config.settings import settings
from core.preprocessor import chunk_for_bert


class BertScorer:

    def __init__(self):
        self.model_id = settings.MODEL_ID
        self.max_tokens = settings.MAX_TOKENS
        self.temperature = settings.TEMPERATURE
        self._model = None
        self._tokenizer = None

    def load(self):
        print(f"Loading model: {self.model_id}")

        # Load tokenizer from base model
        self._tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

        # Load base BERT with classification head
        self._model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased",
            num_labels=2,
            ignore_mismatched_sizes=True,
        )

        # Download and apply LoRA adapter weights
        try:
            adapter_path = hf_hub_download(
                repo_id=self.model_id,
                filename="adapter_model.safetensors",
            )
            print(f"Adapter downloaded: {adapter_path}")
            self._apply_lora_weights(adapter_path)
        except Exception as e:
            print(f"Warning: Could not load adapter weights: {e}")
            print("Running with base BERT — scores will be less accurate.")

        self._model.eval()
        print("Model loaded successfully.")

    def _apply_lora_weights(self, adapter_path: str):
        """
        Merge LoRA weights into base model.

        Key format in safetensors:
          LoRA:       base_model.model.bert.encoder.layer.X....lora_A.weight
          Classifier: base_model.model.classifier.modules_to_save.default.weight
                      base_model.model.classifier.modules_to_save.default.bias

        Scaling = lora_alpha / r = 16 / 16 = 1.0

        LABEL_0 = AI-generated
        LABEL_1 = Human-written
        (confirmed by empirical testing — inverted from model card)
        """
        lora_weights = load_file(adapter_path)

        # Print all keys for debugging
        classifier_keys = [k for k in lora_weights.keys() if "classifier" in k]
        print(f"Classifier keys found: {classifier_keys}")

        # Collect lora_A and lora_B tensors
        lora_A = {}
        lora_B = {}

        for key, tensor in lora_weights.items():
            if key.endswith("lora_A.weight"):
                base = key.replace("base_model.model.", "").replace(".lora_A.weight", "")
                lora_A[base] = tensor
            elif key.endswith("lora_B.weight"):
                base = key.replace("base_model.model.", "").replace(".lora_B.weight", "")
                lora_B[base] = tensor

        # scaling = lora_alpha / r = 16 / 16 = 1.0
        scaling = 16 / 16

        # Get current model state dict
        state_dict = self._model.state_dict()
        merged = 0

        # Merge: W = W_base + scaling * (B @ A)
        for base_key in lora_A:
            if base_key in lora_B:
                weight_key = base_key + ".weight"
                if weight_key in state_dict:
                    A = lora_A[base_key].float()
                    B = lora_B[base_key].float()
                    delta = scaling * (B @ A)
                    state_dict[weight_key] = state_dict[weight_key].float() + delta
                    merged += 1

        print(f"Merged {merged} LoRA layers into base model.")

        # Load classifier weights
        # Format: base_model.model.classifier.modules_to_save.default.weight/bias
        for key, tensor in lora_weights.items():
            if "classifier" in key and "modules_to_save" in key:
                # Map to model's classifier.weight / classifier.bias
                if key.endswith(".weight"):
                    state_dict["classifier.weight"] = tensor.float()
                    print("Loaded classifier.weight")
                elif key.endswith(".bias"):
                    state_dict["classifier.bias"] = tensor.float()
                    print("Loaded classifier.bias")

        self._model.load_state_dict(state_dict)

    def _temperature_scale(self, prob: float) -> float:
        """
        Calibrate raw softmax probability.
        T=1.0 = no change. T>1.0 softens overconfident predictions.
        """
        p = max(min(prob, 0.9999), 0.0001)
        raw_logit = np.log(p / (1 - p))
        scaled_logit = raw_logit / self.temperature
        return float(1 / (1 + np.exp(-scaled_logit)))

    def _predict(self, text: str) -> float:
        """
        Run single inference pass.
        Returns probability that text is AI-generated.
        LABEL_0 = AI, LABEL_1 = Human
        So we return probs[0][0] for AI probability.
        """
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
            padding=True,
        )

        with torch.no_grad():
            outputs = self._model(**inputs)

        probs = torch.softmax(outputs.logits, dim=-1)

        # LABEL_0 = AI probability
        ai_prob = probs[0][0].item()
        return ai_prob

    def score_text(self, text: str) -> dict:
        """
        Score full text. Chunks if longer than max_tokens.
        Returns calibrated AI probability.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        chunks = chunk_for_bert(text, self._tokenizer, self.max_tokens)
        chunk_scores = []

        for chunk_text in chunks:
            raw_prob = self._predict(chunk_text)
            chunk_scores.append(raw_prob)

        raw_ai_probability = float(np.mean(chunk_scores))
        calibrated_probability = self._temperature_scale(raw_ai_probability)

        return {
            "raw_ai_probability": round(raw_ai_probability, 4),
            "ai_probability": round(calibrated_probability, 4),
            "chunks_analyzed": len(chunks),
        }

    def score_sentences(self, sentences: list[str]) -> list[dict]:
        """
        Score each sentence individually for frontend highlighting.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        results = []

        for sentence in sentences:
            if len(sentence) < settings.MIN_SENTENCE_LENGTH:
                results.append({
                    "sentence": sentence,
                    "ai_probability": 0.5,
                    "reliable": False,
                })
                continue

            try:
                raw_prob = self._predict(sentence)
                calibrated = self._temperature_scale(raw_prob)
                results.append({
                    "sentence": sentence,
                    "ai_probability": round(calibrated, 4),
                    "reliable": True,
                })
            except Exception:
                results.append({
                    "sentence": sentence,
                    "ai_probability": 0.5,
                    "reliable": False,
                })

        return results


# Module-level singleton — imported by routes
bert_scorer = BertScorer()# core/bert_scorer.py
# Loads slop-detector-bert by merging LoRA weights directly into BERT.
# Key findings from adapter_config.json:
#   - lora_alpha=16, r=16, scaling=1.0
#   - modules_to_save=["classifier"] — saved with different key format
#   - LABEL_0 = AI, LABEL_1 = Human (inverted from model card)

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from config.settings import settings
from core.preprocessor import chunk_for_bert


class BertScorer:

    def __init__(self):
        self.model_id = settings.MODEL_ID
        self.max_tokens = settings.MAX_TOKENS
        self.temperature = settings.TEMPERATURE
        self._model = None
        self._tokenizer = None

    def load(self):
        print(f"Loading model: {self.model_id}")

        # Load tokenizer from base model
        self._tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

        # Load base BERT with classification head
        self._model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased",
            num_labels=2,
            ignore_mismatched_sizes=True,
        )

        # Download and apply LoRA adapter weights
        try:
            adapter_path = hf_hub_download(
                repo_id=self.model_id,
                filename="adapter_model.safetensors",
            )
            print(f"Adapter downloaded: {adapter_path}")
            self._apply_lora_weights(adapter_path)
        except Exception as e:
            print(f"Warning: Could not load adapter weights: {e}")
            print("Running with base BERT — scores will be less accurate.")

        self._model.eval()
        print("Model loaded successfully.")

    def _apply_lora_weights(self, adapter_path: str):
        """
        Merge LoRA weights into base model.

        Key format in safetensors:
          LoRA:       base_model.model.bert.encoder.layer.X....lora_A.weight
          Classifier: base_model.model.classifier.modules_to_save.default.weight
                      base_model.model.classifier.modules_to_save.default.bias

        Scaling = lora_alpha / r = 16 / 16 = 1.0

        LABEL_0 = AI-generated
        LABEL_1 = Human-written
        (confirmed by empirical testing — inverted from model card)
        """
        lora_weights = load_file(adapter_path)

        # Print all keys for debugging
        classifier_keys = [k for k in lora_weights.keys() if "classifier" in k]
        print(f"Classifier keys found: {classifier_keys}")

        # Collect lora_A and lora_B tensors
        lora_A = {}
        lora_B = {}

        for key, tensor in lora_weights.items():
            if key.endswith("lora_A.weight"):
                base = key.replace("base_model.model.", "").replace(".lora_A.weight", "")
                lora_A[base] = tensor
            elif key.endswith("lora_B.weight"):
                base = key.replace("base_model.model.", "").replace(".lora_B.weight", "")
                lora_B[base] = tensor

        # scaling = lora_alpha / r = 16 / 16 = 1.0
        scaling = 16 / 16

        # Get current model state dict
        state_dict = self._model.state_dict()
        merged = 0

        # Merge: W = W_base + scaling * (B @ A)
        for base_key in lora_A:
            if base_key in lora_B:
                weight_key = base_key + ".weight"
                if weight_key in state_dict:
                    A = lora_A[base_key].float()
                    B = lora_B[base_key].float()
                    delta = scaling * (B @ A)
                    state_dict[weight_key] = state_dict[weight_key].float() + delta
                    merged += 1

        print(f"Merged {merged} LoRA layers into base model.")

        # Load classifier weights
        # Format: base_model.model.classifier.weight / bias
        for key, tensor in lora_weights.items():
            if "classifier" in key:
                clean_key = key.replace("base_model.model.", "")
                if clean_key in state_dict:
                    state_dict[clean_key] = tensor.float()
                    print(f"Loaded {clean_key} {tensor.shape}")

        self._model.load_state_dict(state_dict)

    def _temperature_scale(self, prob: float) -> float:
        """
        Calibrate raw softmax probability.
        T=1.0 = no change. T>1.0 softens overconfident predictions.
        """
        p = max(min(prob, 0.9999), 0.0001)
        raw_logit = np.log(p / (1 - p))
        scaled_logit = raw_logit / self.temperature
        return float(1 / (1 + np.exp(-scaled_logit)))

    def _predict(self, text: str) -> float:
        """
        Run single inference pass.
        Returns probability that text is AI-generated.
        LABEL_0 = AI, LABEL_1 = Human
        So we return probs[0][0] for AI probability.
        """
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
            padding=True,
        )

        with torch.no_grad():
            outputs = self._model(**inputs)

        probs = torch.softmax(outputs.logits, dim=-1)

        # LABEL_0 = AI probability
        ai_prob = probs[0][0].item()
        return ai_prob

    def score_text(self, text: str) -> dict:
        """
        Score full text. Chunks if longer than max_tokens.
        Returns calibrated AI probability.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        chunks = chunk_for_bert(text, self._tokenizer, self.max_tokens)
        chunk_scores = []

        for chunk_text in chunks:
            raw_prob = self._predict(chunk_text)
            chunk_scores.append(raw_prob)

        raw_ai_probability = float(np.mean(chunk_scores))
        calibrated_probability = self._temperature_scale(raw_ai_probability)

        return {
            "raw_ai_probability": round(raw_ai_probability, 4),
            "ai_probability": round(calibrated_probability, 4),
            "chunks_analyzed": len(chunks),
        }

    def score_sentences(self, sentences: list[str]) -> list[dict]:
        """
        Score each sentence individually for frontend highlighting.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        results = []

        for sentence in sentences:
            if len(sentence) < settings.MIN_SENTENCE_LENGTH:
                results.append({
                    "sentence": sentence,
                    "ai_probability": 0.5,
                    "reliable": False,
                })
                continue

            try:
                raw_prob = self._predict(sentence)
                calibrated = self._temperature_scale(raw_prob)
                results.append({
                    "sentence": sentence,
                    "ai_probability": round(calibrated, 4),
                    "reliable": True,
                })
            except Exception:
                results.append({
                    "sentence": sentence,
                    "ai_probability": 0.5,
                    "reliable": False,
                })

        return results


# Module-level singleton — imported by routes
bert_scorer = BertScorer()