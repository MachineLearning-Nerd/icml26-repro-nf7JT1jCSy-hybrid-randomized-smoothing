"""Actual-model machinery for the exactly-ten Claim 1 repair.

The classifier is a pinned CLIP binary image/text matcher.  The certificate
only consumes its black-box class counts, so the experiment directly exercises
the paper's model-agnostic claim on genuine multimodal data.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import re
from typing import Iterable, Sequence

import numpy as np
from PIL import Image
from scipy.special import ndtr
from scipy.stats import beta as beta_distribution


EXPECTED_ROUTES = tuple(range(1, 11))
MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def validate_exactly_ten_routes(route_numbers: Iterable[int]) -> None:
    observed = tuple(route_numbers)
    if observed != EXPECTED_ROUTES:
        raise ValueError(f"expected routes {EXPECTED_ROUTES} exactly; observed {observed}")


def clopper_pearson_lcb(successes: int, trials: int, alpha: float = 0.01) -> float:
    if not 0 <= successes <= trials or trials <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid binomial confidence-bound arguments")
    if successes == 0:
        return 0.0
    return float(beta_distribution.ppf(alpha, successes, trials - successes + 1))


def grouped_uniform(d: int, beta: float, vocabulary_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent NumPy version of the official grouped uniform kernel."""
    if d < 0 or vocabulary_size < 3 or not 0 < beta < 1:
        raise ValueError("invalid uniform-kernel parameters")
    alpha = beta / (vocabulary_size - 1)
    keep = 1.0 - beta
    clean, adversarial, ratios = [], [], []
    for i in range(d + 1):
        for j in range(d + 1):
            if i + j < d:
                continue
            common = i + j - d
            clean_only = i - common
            multiplicity = (
                math.comb(d, i)
                * math.comb(i, clean_only)
                * (vocabulary_size - 2) ** common
            )
            p_clean = alpha**i * keep ** (d - i)
            p_adversarial = alpha**j * keep ** (d - j)
            clean.append(p_clean * multiplicity)
            adversarial.append(p_adversarial * multiplicity)
            ratios.append(0.0 if p_clean == 0 else p_adversarial / p_clean)
    return np.asarray(clean), np.asarray(adversarial), np.asarray(ratios)


def grouped_absorbing(d: int, beta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    value = beta**d
    return (
        np.asarray([1.0 - value, value]),
        np.asarray([0.0, value]),
        np.asarray([0.0, 1.0]),
    )


def _f_sigma(log_t: float, radius: float, sigma: float, clean: np.ndarray, ratios: np.ndarray) -> float:
    safe_ratios = np.maximum(ratios, 1e-300)
    argument = (
        0.5 * radius * radius + sigma * sigma * (log_t - np.log(safe_ratios))
    ) / max(sigma * radius, 1e-300)
    return float(np.sum(clean * ndtr(argument)))


def _v_sigma(log_t: float, radius: float, sigma: float, adversarial: np.ndarray, ratios: np.ndarray) -> float:
    safe_ratios = np.maximum(ratios, 1e-300)
    argument = (
        0.5 * radius * radius + sigma * sigma * (log_t - np.log(safe_ratios))
    ) / max(sigma * radius, 1e-300) - radius / sigma
    return float(np.sum(adversarial * ndtr(argument)))


def solve_log_t(p_a: float, radius: float, sigma: float, clean: np.ndarray, ratios: np.ndarray) -> float:
    low, high = -700.0, 700.0
    for _ in range(180):
        middle = (low + high) / 2.0
        if _f_sigma(middle, radius, sigma, clean, ratios) >= p_a:
            high = middle
        else:
            low = middle
    return (low + high) / 2.0


def certify_radius(
    p_a: float,
    threshold: float,
    sigma: float,
    clean: np.ndarray,
    adversarial: np.ndarray,
    ratios: np.ndarray,
    radius_max: float = 2.0,
) -> float:
    if p_a <= threshold:
        return 0.0
    low, high = 0.0, float(radius_max)
    for _ in range(100):
        middle = (low + high) / 2.0
        log_t = solve_log_t(p_a, middle, sigma, clean, ratios)
        if _v_sigma(log_t, middle, sigma, adversarial, ratios) >= threshold:
            low = middle
        else:
            high = middle
    return float(low)


def sample_suffixes(
    base_text: str,
    centers: Sequence[int],
    vocabulary: Sequence[str],
    beta: float,
    count: int,
    rng: np.random.Generator,
) -> list[str]:
    """Sample a symmetric word-level channel; symbol 0 is the empty suffix."""
    size = len(vocabulary)
    if size < 3 or vocabulary[0] != "":
        raise ValueError("vocabulary must begin with the empty symbol")
    outputs = []
    for _ in range(count):
        symbols = []
        for center in centers:
            chosen = int(center)
            if rng.random() < beta:
                draw = int(rng.integers(0, size - 1))
                chosen = draw if draw < center else draw + 1
            if chosen:
                symbols.append(vocabulary[chosen])
        outputs.append(base_text if not symbols else f"{base_text} {' '.join(symbols)}")
    return outputs


def vocabulary_from_captions(captions: Sequence[str], size: int = 101) -> list[str]:
    counts: dict[str, int] = {}
    for caption in captions:
        for word in re.findall(r"[a-z]{3,}", caption.lower()):
            counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts, key=lambda word: (-counts[word], word))
    if len(ranked) < size - 1:
        raise ValueError("not enough caption vocabulary")
    return [""] + ranked[: size - 1]


def image_from_parquet_value(value: dict[str, object]) -> Image.Image:
    payload = value.get("bytes")
    if not isinstance(payload, bytes):
        raise ValueError("parquet image has no byte payload")
    return Image.open(io.BytesIO(payload)).convert("RGB")


@dataclass(frozen=True)
class MonteCarloResult:
    successes: int
    trials: int
    p_hat: float
    p_lcb: float


class ClipMatcher:
    """Thin pinned CLIP adapter exposing only black-box binary predictions."""

    def __init__(self, device: str = "cuda") -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).eval().to(self.device)
        self.processor = CLIPProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=False
        )

    def pixels(self, images: Sequence[Image.Image]):
        return self.processor(images=list(images), return_tensors="pt")["pixel_values"]

    def image_embeddings(self, pixel_values, batch_size: int = 128) -> np.ndarray:
        chunks = []
        with self.torch.inference_mode():
            for start in range(0, len(pixel_values), batch_size):
                values = pixel_values[start : start + batch_size].to(self.device)
                embedding = self.model.get_image_features(pixel_values=values)
                embedding = embedding / embedding.norm(dim=1, keepdim=True)
                chunks.append(embedding.cpu().numpy())
        return np.concatenate(chunks)

    def text_embeddings(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        chunks = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                tokens = self.processor(
                    text=list(texts[start : start + batch_size]),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                embedding = self.model.get_text_features(**tokens)
                embedding = embedding / embedding.norm(dim=1, keepdim=True)
                chunks.append(embedding.cpu().numpy())
        return np.concatenate(chunks)

    def paired_scores(self, pixel_values, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        if len(pixel_values) != len(texts):
            raise ValueError("pixel/text batch lengths differ")
        image = self.image_embeddings(pixel_values, batch_size=batch_size)
        text = self.text_embeddings(texts, batch_size=max(batch_size, 128))
        return np.einsum("ij,ij->i", image, text)

    def monte_carlo(
        self,
        base_pixels,
        base_text: str,
        target_positive: bool,
        score_threshold: float,
        centers: Sequence[int],
        vocabulary: Sequence[str],
        beta: float,
        sigma: float,
        trials: int,
        seed: int,
        batch_size: int = 128,
    ) -> MonteCarloResult:
        rng = np.random.default_rng(seed)
        torch_generator = self.torch.Generator(device=self.device).manual_seed(seed)
        successes = 0
        completed = 0
        with self.torch.inference_mode():
            while completed < trials:
                count = min(batch_size, trials - completed)
                texts = sample_suffixes(base_text, centers, vocabulary, beta, count, rng)
                pixels = base_pixels.to(self.device).repeat(count, 1, 1, 1)
                if sigma > 0:
                    noise = self.torch.randn(
                        pixels.shape,
                        generator=torch_generator,
                        device=self.device,
                        dtype=pixels.dtype,
                    )
                    pixels = pixels + sigma * noise
                image = self.model.get_image_features(pixel_values=pixels)
                image = image / image.norm(dim=1, keepdim=True)
                tokens = self.processor(
                    text=texts, return_tensors="pt", padding=True, truncation=True
                )
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                text = self.model.get_text_features(**tokens)
                text = text / text.norm(dim=1, keepdim=True)
                scores = (image * text).sum(dim=1)
                predictions = scores >= score_threshold
                if target_positive:
                    successes += int(predictions.sum().item())
                else:
                    successes += int((~predictions).sum().item())
                completed += count
        return MonteCarloResult(
            successes=successes,
            trials=trials,
            p_hat=successes / trials,
            p_lcb=clopper_pearson_lcb(successes, trials),
        )
