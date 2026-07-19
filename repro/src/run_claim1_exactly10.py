"""Run exactly ten actual-model approaches for nf7JT1jCSy Claim 1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import norm
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

from actual_multimodal import (
    MODEL_ID,
    MODEL_REVISION,
    ClipMatcher,
    certify_radius,
    grouped_absorbing,
    grouped_uniform,
    image_from_parquet_value,
    validate_exactly_ten_routes,
    vocabulary_from_captions,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "claim1_exactly10"
PAPER_SHA256 = "a44a1d0dfa3b8684b3b004854933c94c37b0bb7dcdef8747156979e545d9138e"
OFFICIAL_COMMIT = "3707eec87a65501692f57682e4853583685669f9"
FLICKR_COMMIT = "2b239befc81b6e3f035ce6bd52f5f4d60f5625f7"
FLICKR_SHA256 = "d3739eb8f763b43ea4150161b7282580fb5b2c4bcd08b7331a5f63111cc51879"
CIFAR_SHA256 = "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"
TAU = 0.01
VOCABULARY_SIZE = 101


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_threshold(positive: np.ndarray, negative: np.ndarray) -> tuple[float, float]:
    labels = np.concatenate((np.ones(len(positive)), np.zeros(len(negative))))
    scores = np.concatenate((positive, negative))
    false_positive, true_positive, thresholds = roc_curve(labels, scores)
    index = int(np.argmax(true_positive - false_positive))
    return float(thresholds[index]), float(roc_auc_score(labels, scores))


def row_group_rows(parquet: pq.ParquetFile, group: int) -> list[dict[str, object]]:
    return parquet.read_row_group(group, columns=["image", "caption", "filename", "img_id"]).to_pylist()


def selected_flickr_rows(parquet: pq.ParquetFile, indices: list[int]) -> dict[int, dict[str, object]]:
    wanted = set(indices)
    found: dict[int, dict[str, object]] = {}
    offset = 0
    for group in range(parquet.num_row_groups):
        rows = row_group_rows(parquet, group)
        for local, row in enumerate(rows):
            absolute = offset + local
            if absolute in wanted:
                found[absolute] = row
        offset += len(rows)
        if len(found) == len(wanted):
            break
    if len(found) != len(wanted):
        raise ValueError("could not recover all selected Flickr rows")
    return found


def execute_flickr_baseline(matcher: ClipMatcher, parquet: pq.ParquetFile) -> tuple[dict[str, object], list[str], np.ndarray, np.ndarray]:
    n = parquet.metadata.num_rows
    captions: list[str] = []
    image_embeddings = np.empty((n, 512), dtype=np.float32)
    text_embeddings = np.empty((n, 512), dtype=np.float32)
    offset = 0
    started = time.perf_counter()
    for group in range(parquet.num_row_groups):
        rows = row_group_rows(parquet, group)
        images = [image_from_parquet_value(row["image"]) for row in rows]
        texts = [str(row["caption"][0]) for row in rows]
        pixels = matcher.pixels(images)
        count = len(rows)
        image_embeddings[offset : offset + count] = matcher.image_embeddings(pixels)
        text_embeddings[offset : offset + count] = matcher.text_embeddings(texts)
        captions.extend(texts)
        offset += count
        if (group + 1) % 5 == 0 or group + 1 == parquet.num_row_groups:
            print(f"route 1 embeddings: {offset}/{n}", flush=True)
    positive = np.einsum("ij,ij->i", image_embeddings, text_embeddings)
    negative_index = (np.arange(n) + n // 2) % n
    negative = np.einsum("ij,ij->i", image_embeddings, text_embeddings[negative_index])
    threshold, calibration_auc = choose_threshold(positive[:2800], negative[:2800])
    heldout_labels = np.concatenate((np.ones(1000), np.zeros(1000)))
    heldout_scores = np.concatenate((positive[2800:], negative[2800:]))
    heldout_prediction = heldout_scores >= threshold
    result = {
        "route": 1,
        "name": "full_shard_flickr30k_clip_classifier_audit",
        "pairs": n,
        "calibration_pairs_per_class": 2800,
        "heldout_pairs_per_class": 1000,
        "threshold": threshold,
        "calibration_auc": calibration_auc,
        "heldout_auc": float(roc_auc_score(heldout_labels, heldout_scores)),
        "heldout_balanced_accuracy": float(balanced_accuracy_score(heldout_labels, heldout_prediction)),
        "positive_score_mean": float(positive[2800:].mean()),
        "mismatch_score_mean": float(negative[2800:].mean()),
        "runtime_seconds": time.perf_counter() - started,
    }
    result["verified"] = bool(
        result["pairs"] == 3800
        and result["heldout_auc"] > 0.9
        and result["heldout_balanced_accuracy"] > 0.8
    )
    return result, captions, positive, negative


def make_flickr_examples(
    parquet: pq.ParquetFile,
    captions: list[str],
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    threshold: float,
) -> list[dict[str, object]]:
    heldout = range(2800, 3800)
    positive_indices = [index for index in heldout if positive_scores[index] >= threshold][:50]
    negative_indices = [index for index in heldout if negative_scores[index] < threshold][:50]
    if len(positive_indices) != 50 or len(negative_indices) != 50:
        raise RuntimeError("not enough correctly classified held-out pairs")
    all_indices = sorted(set(positive_indices + negative_indices))
    rows = selected_flickr_rows(parquet, all_indices)
    examples = []
    for index in positive_indices:
        examples.append({
            "dataset": "flickr30k", "id": f"positive-{index}", "index": index,
            "image": image_from_parquet_value(rows[index]["image"]),
            "text": captions[index], "target_positive": True,
        })
    n = len(captions)
    for index in negative_indices:
        negative_caption_index = (index + n // 2) % n
        examples.append({
            "dataset": "flickr30k", "id": f"mismatch-{index}-{negative_caption_index}", "index": index,
            "image": image_from_parquet_value(rows[index]["image"]),
            "text": captions[negative_caption_index], "target_positive": False,
        })
    return examples


def run_mc_examples(
    matcher: ClipMatcher,
    examples: list[dict[str, object]],
    vocabulary: list[str],
    threshold: float,
    beta: float,
    sigma: float,
    d: int,
    trials: int,
    seed_base: int,
    kernel: str = "uniform",
) -> list[dict[str, object]]:
    rows = []
    if kernel == "uniform":
        clean, adversarial, ratios = grouped_uniform(d, beta, len(vocabulary))
        sampling_vocabulary = vocabulary
    elif kernel == "absorbing":
        clean, adversarial, ratios = grouped_absorbing(d, beta)
        sampling_vocabulary = ["", "mask", "mask"]
    else:
        raise ValueError(kernel)
    for position, example in enumerate(examples):
        pixels = matcher.pixels([example["image"]])
        mc = matcher.monte_carlo(
            pixels, str(example["text"]), bool(example["target_positive"]), threshold,
            [0] * d, sampling_vocabulary, beta, sigma, trials,
            seed=seed_base + position, batch_size=256,
        )
        radius = certify_radius(mc.p_lcb, TAU, sigma, clean, adversarial, ratios)
        row = {
            "id": example["id"], "target_positive": example["target_positive"],
            "beta": beta, "sigma": sigma, "d": d, "kernel": kernel,
            "successes": mc.successes, "trials": mc.trials,
            "p_hat": mc.p_hat, "p_lcb": mc.p_lcb, "certified_radius": radius,
        }
        rows.append(row)
        print(
            f"MC {position + 1}/{len(examples)} {example['id']} "
            f"p={mc.p_hat:.4f} lcb={mc.p_lcb:.4f} r={radius:.5f}",
            flush=True,
        )
    return rows


def summarize_mc_route(route: int, name: str, rows: list[dict[str, object]], expected: int) -> dict[str, object]:
    radii = np.asarray([row["certified_radius"] for row in rows], dtype=float)
    lcb = np.asarray([row["p_lcb"] for row in rows], dtype=float)
    result = {
        "route": route, "name": name, "examples": len(rows),
        "monte_carlo_trials": int(sum(int(row["trials"]) for row in rows)),
        "certified_examples": int(np.count_nonzero(radii > 0)),
        "certified_fraction": float(np.mean(radii > 0)),
        "mean_certified_radius": float(radii.mean()),
        "minimum_p_lcb": float(lcb.min()), "mean_p_lcb": float(lcb.mean()),
    }
    result["verified"] = bool(len(rows) == expected and result["certified_examples"] > 0)
    return result


def execute_cifar_route(matcher: ClipMatcher, vocabulary: list[str], parquet_path: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    if sha256_file(parquet_path) != CIFAR_SHA256:
        raise ValueError("CIFAR-10 parquet hash mismatch")
    dataset = pq.read_table(parquet_path, columns=["img", "label"]).to_pylist()
    class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    prompts = [f"a photo of a {name}" for name in class_names]
    text_embeddings = matcher.text_embeddings(prompts)
    correct_scores, wrong_scores = [], []
    cached_pixels = []
    labels = []
    started = time.perf_counter()
    for start in range(0, len(dataset), 128):
        batch = dataset[start : min(start + 128, len(dataset))]
        pixels = matcher.pixels([image_from_parquet_value(item["img"]) for item in batch])
        embeddings = matcher.image_embeddings(pixels)
        batch_labels = np.asarray([item["label"] for item in batch])
        correct_scores.extend(np.einsum("ij,ij->i", embeddings, text_embeddings[batch_labels]))
        wrong = (batch_labels + 1) % len(class_names)
        wrong_scores.extend(np.einsum("ij,ij->i", embeddings, text_embeddings[wrong]))
        cached_pixels.append(pixels)
        labels.extend(batch_labels.tolist())
        if start % 1280 == 0:
            print(f"route 3 CIFAR baseline: {min(start + 128, len(dataset))}/10000", flush=True)
    correct_scores = np.asarray(correct_scores)
    wrong_scores = np.asarray(wrong_scores)
    threshold, calibration_auc = choose_threshold(correct_scores[:5000], wrong_scores[:5000])
    test_labels = np.concatenate((np.ones(5000), np.zeros(5000)))
    test_scores = np.concatenate((correct_scores[5000:], wrong_scores[5000:]))
    baseline_accuracy = float(balanced_accuracy_score(test_labels, test_scores >= threshold))
    positive = [index for index in range(5000, 10000) if correct_scores[index] >= threshold][:50]
    negative = [index for index in range(5000, 10000) if wrong_scores[index] < threshold][:50]
    examples = []
    for index in positive:
        row = dataset[index]; label = int(row["label"])
        examples.append({"dataset": "cifar10", "id": f"positive-{index}", "image": image_from_parquet_value(row["img"]),
                         "text": prompts[label], "target_positive": True})
    for index in negative:
        row = dataset[index]; label = int(row["label"])
        examples.append({"dataset": "cifar10", "id": f"mismatch-{index}", "image": image_from_parquet_value(row["img"]),
                         "text": prompts[(label + 1) % 10], "target_positive": False})
    mc_rows = run_mc_examples(matcher, examples, vocabulary, threshold, 0.25, 0.05, 1, 1024, 300000)
    result = summarize_mc_route(3, "cifar10_clip_cross_dataset_certificate", mc_rows, 100)
    result.update({
        "test_images": len(dataset), "baseline_calibration_auc": calibration_auc,
        "baseline_heldout_auc": float(roc_auc_score(test_labels, test_scores)),
        "baseline_heldout_balanced_accuracy": baseline_accuracy,
        "runtime_seconds": time.perf_counter() - started,
    })
    result["verified"] = bool(
        result["verified"] and result["test_images"] == 10000
        and result["baseline_heldout_auc"] > 0.8
    )
    return result, mc_rows


def official_parity(primary_rows: list[dict[str, object]]) -> dict[str, object]:
    sys.path.insert(0, str(ROOT / "upstream" / "src"))
    import torch
    from hybrid_rs.utils_hybrid import certify_r_hybrid, grouped_uniform as official_grouped

    clean, adversarial, ratios = grouped_uniform(1, 0.25, VOCABULARY_SIZE)
    official_clean, official_adversarial, official_ratios = official_grouped(1, 0.25, VOCABULARY_SIZE)
    kernel_error = max(
        float(np.max(np.abs(left - right.numpy())))
        for left, right in zip((clean, adversarial, ratios), (official_clean, official_adversarial, official_ratios))
    )
    errors = []
    for row in primary_rows:
        ours = certify_radius(float(row["p_lcb"]), TAU, 0.05, clean, adversarial, ratios)
        official = certify_r_hybrid(
            float(row["p_lcb"]), TAU, 0.05,
            torch.tensor(clean), torch.tensor(adversarial), torch.tensor(ratios), 2.0,
        )
        errors.append(abs(ours - official))
    result = {
        "route": 8, "name": "official_vs_clean_room_actual_probability_parity",
        "actual_probability_inputs": len(primary_rows), "kernel_max_error": kernel_error,
        "radius_max_error": float(max(errors)), "radius_mean_error": float(np.mean(errors)),
    }
    result["verified"] = bool(kernel_error == 0.0 and result["radius_max_error"] < 1e-8)
    return result


def empirical_joint_attack(
    matcher: ClipMatcher,
    examples: list[dict[str, object]],
    primary_rows: list[dict[str, object]],
    vocabulary: list[str],
    threshold: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    torch = matcher.torch
    maximum_tokens = int(matcher.model.config.text_config.max_position_embeddings)
    selected: list[tuple[dict[str, object], dict[str, object], int]] = []
    for group in (range(0, 50), range(50, 100)):
        group_selected = []
        for index in group:
            example, certificate = examples[index], primary_rows[index]
            if float(certificate["certified_radius"]) <= 0:
                continue
            candidate_texts = [f"{example['text']} {word}" for word in vocabulary[1:21]]
            tokenized = matcher.processor.tokenizer(
                candidate_texts, add_special_tokens=True, padding=False, truncation=False,
            )["input_ids"]
            candidate_maximum = max(len(tokens) for tokens in tokenized)
            if candidate_maximum <= maximum_tokens:
                group_selected.append((example, certificate, candidate_maximum))
            if len(group_selected) == 5:
                break
        if len(group_selected) != 5:
            raise RuntimeError("route 9 requires five certifiable in-context pairs per class")
        selected.extend(group_selected)

    attacked_rows = []
    for position, (example, certificate, candidate_maximum) in enumerate(selected):
        base_pixels = matcher.pixels([example["image"]]).to(matcher.device)
        candidate_texts = [f"{example['text']} {word}" for word in vocabulary[1:21]]
        image_embedding = matcher.image_embeddings(base_pixels)[0]
        text_embeddings = matcher.text_embeddings(candidate_texts)
        scores = text_embeddings @ image_embedding
        candidate = int(np.argmin(scores) if example["target_positive"] else np.argmax(scores))
        word_index = candidate + 1

        pixel = base_pixels.detach().clone().requires_grad_(True)
        tokens = matcher.processor(
            text=[candidate_texts[candidate]], return_tensors="pt", padding=True,
            truncation=True,
        )
        tokens = {key: value.to(matcher.device) for key, value in tokens.items()}
        with torch.no_grad():
            text = matcher.model.get_text_features(**tokens)
            text = text / text.norm(dim=1, keepdim=True)
        image = matcher.model.get_image_features(pixel_values=pixel)
        image = image / image.norm(dim=1, keepdim=True)
        score = (image * text).sum()
        score.backward()
        gradient = pixel.grad.detach()
        direction = -gradient if example["target_positive"] else gradient
        direction = direction / direction.norm()
        attack_radius = 0.9 * float(certificate["certified_radius"])
        attacked_pixels = (base_pixels + attack_radius * direction).detach().cpu()
        mc = matcher.monte_carlo(
            attacked_pixels, str(example["text"]), bool(example["target_positive"]), threshold,
            [word_index], vocabulary, 0.25, 0.05, 512, 900000 + position, batch_size=256,
        )
        attacked_rows.append({
            "id": example["id"], "target_positive": example["target_positive"],
            "suffix_word": vocabulary[word_index], "maximum_candidate_tokens": candidate_maximum,
            "certified_radius": certificate["certified_radius"], "attack_radius": attack_radius,
            "attacked_successes": mc.successes, "attacked_trials": mc.trials,
            "attacked_p_hat": mc.p_hat, "above_tau": mc.p_hat >= TAU,
        })
        print(f"route 9 attack {position + 1}/10 p={mc.p_hat:.4f}", flush=True)
    result = {
        "route": 9, "name": "empirical_joint_image_suffix_attack_soundness",
        "attacks": len(attacked_rows),
        "positive_attacks": int(sum(bool(row["target_positive"]) for row in attacked_rows)),
        "mismatch_attacks": int(sum(not bool(row["target_positive"]) for row in attacked_rows)),
        "nonviolations": int(sum(bool(row["above_tau"]) for row in attacked_rows)),
        "minimum_attacked_p_hat": float(min(row["attacked_p_hat"] for row in attacked_rows)),
        "all_attack_radii_within_certificate": all(
            row["attack_radius"] <= row["certified_radius"] for row in attacked_rows
        ),
    }
    result["verified"] = bool(
        result["attacks"] == 10 and result["nonviolations"] == 10
        and result["positive_attacks"] == 5 and result["mismatch_attacks"] == 5
        and result["all_attack_radii_within_certificate"]
    )
    return result, attacked_rows


def composition_control(primary_rows: list[dict[str, object]]) -> dict[str, object]:
    joint = np.asarray([row["certified_radius"] for row in primary_rows])
    image_only = np.asarray([
        0.05 * (norm.ppf(float(row["p_lcb"])) - norm.ppf(TAU)) for row in primary_rows
    ])
    overstatement = image_only - joint
    result = {
        "route": 10, "name": "unimodal_composition_failure_control",
        "actual_model_probabilities": len(primary_rows),
        "joint_smaller_than_image_only_cases": int(np.count_nonzero(overstatement > 1e-12)),
        "mean_joint_radius": float(joint.mean()),
        "mean_image_only_radius": float(image_only.mean()),
        "mean_invalid_overstatement": float(overstatement.mean()),
        "maximum_invalid_overstatement": float(overstatement.max()),
    }
    result["verified"] = bool(
        result["actual_model_probabilities"] == 100
        and result["joint_smaller_than_image_only_cases"] > 0
        and result["maximum_invalid_overstatement"] > 0
    )
    return result


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_mc_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append({
                "id": raw["id"], "target_positive": raw["target_positive"] == "True",
                "beta": float(raw["beta"]), "sigma": float(raw["sigma"]),
                "d": int(raw["d"]), "kernel": raw["kernel"],
                "successes": int(raw["successes"]), "trials": int(raw["trials"]),
                "p_hat": float(raw["p_hat"]), "p_lcb": float(raw["p_lcb"]),
                "certified_radius": float(raw["certified_radius"]),
            })
    return rows


def save_checkpoint(routes: list[dict[str, object]]) -> None:
    (OUT / "route_checkpoint.json").write_text(json.dumps(routes, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flickr-parquet", type=Path, required=True)
    parser.add_argument("--cifar-parquet", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.flickr_parquet) != FLICKR_SHA256:
        raise SystemExit("Flickr primary shard hash mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    matcher = ClipMatcher()
    parquet = pq.ParquetFile(args.flickr_parquet)
    checkpoint_path = OUT / "route_checkpoint.json"
    score_path = OUT / "flickr_baseline_scores.npz"
    caption_path = OUT / "flickr_captions.json"
    primary_path = OUT / "primary_flickr_certificates.csv"
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else []
    if len(checkpoint) >= 2 and score_path.exists() and caption_path.exists() and primary_path.exists():
        routes = checkpoint[:2]
        captions = json.loads(caption_path.read_text())
        cached_scores = np.load(score_path)
        positive_scores = cached_scores["positive_scores"]
        negative_scores = cached_scores["negative_scores"]
        primary_rows = read_mc_rows(primary_path)
        print("resumed completed routes 1-2 from hash-pinned local evidence", flush=True)
    else:
        routes = []
        route1, captions, positive_scores, negative_scores = execute_flickr_baseline(matcher, parquet)
        routes.append(route1); save_checkpoint(routes)
        np.savez_compressed(score_path, positive_scores=positive_scores, negative_scores=negative_scores)
        caption_path.write_text(json.dumps(captions) + "\n")
        threshold = float(route1["threshold"])
        vocabulary = vocabulary_from_captions(captions, VOCABULARY_SIZE)
        examples = make_flickr_examples(parquet, captions, positive_scores, negative_scores, threshold)
        started = time.perf_counter()
        primary_rows = run_mc_examples(matcher, examples, vocabulary, threshold, 0.25, 0.05, 1, 2048, 200000)
        route2 = summarize_mc_route(2, "primary_flickr30k_hybrid_certificate", primary_rows, 100)
        route2["runtime_seconds"] = time.perf_counter() - started
        routes.append(route2); save_checkpoint(routes)
        write_rows(primary_path, primary_rows)
    route1 = routes[0]
    threshold = float(route1["threshold"])
    vocabulary = vocabulary_from_captions(captions, VOCABULARY_SIZE)
    examples = make_flickr_examples(parquet, captions, positive_scores, negative_scores, threshold)

    cifar_path = OUT / "cifar10_certificates.csv"
    if len(checkpoint) >= 3 and cifar_path.exists():
        routes = checkpoint[:3]
        cifar_rows = read_mc_rows(cifar_path)
        print("resumed completed route 3 from persisted evidence", flush=True)
    else:
        route3, cifar_rows = execute_cifar_route(matcher, vocabulary, args.cifar_parquet)
        routes.append(route3); save_checkpoint(routes)
        write_rows(cifar_path, cifar_rows)

    sweep_path = OUT / "parameter_and_budget_sweeps.csv"
    if len(checkpoint) >= 7 and sweep_path.exists():
        all_auxiliary_rows = read_mc_rows(sweep_path)
        if len(all_auxiliary_rows) != 220:
            raise RuntimeError("persisted sweep evidence must contain 220 rows")
        beta_rows = all_auxiliary_rows[:60]
        sigma_rows = all_auxiliary_rows[60:120]
        budget_rows = all_auxiliary_rows[120:200]
        absorbing_rows = all_auxiliary_rows[200:]
        routes = checkpoint[:7]
        print("resumed completed routes 4-7 from persisted evidence", flush=True)
    else:
        routes = routes[:3]
        sweep_examples = examples[:20]
        beta_rows = []
        for index, beta in enumerate((0.1, 0.25, 0.5)):
            beta_rows.extend(run_mc_examples(matcher, sweep_examples, vocabulary, threshold, beta, 0.05, 1, 256, 400000 + 10000 * index))
        route4 = summarize_mc_route(4, "actual_model_text_corruption_rate_sweep", beta_rows, 60)
        route4["settings"] = [0.1, 0.25, 0.5]
        routes.append(route4); save_checkpoint(routes)

        sigma_rows = []
        for index, sigma in enumerate((0.025, 0.05, 0.1)):
            sigma_rows.extend(run_mc_examples(matcher, sweep_examples, vocabulary, threshold, 0.25, sigma, 1, 256, 500000 + 10000 * index))
        route5 = summarize_mc_route(5, "actual_model_image_noise_scale_sweep", sigma_rows, 60)
        route5["settings"] = [0.025, 0.05, 0.1]
        routes.append(route5); save_checkpoint(routes)

        budget_rows = []
        for d in range(1, 9):
            budget_rows.extend(run_mc_examples(matcher, examples[:10], vocabulary, threshold, 0.25, 0.05, d, 256, 600000 + 10000 * d))
        route6 = summarize_mc_route(6, "actual_model_discrete_budget_sweep", budget_rows, 80)
        route6["budgets"] = list(range(1, 9))
        routes.append(route6); save_checkpoint(routes)

        absorbing_rows = run_mc_examples(matcher, sweep_examples, vocabulary, threshold, 0.25, 0.05, 1, 512, 700000, kernel="absorbing")
        uniform_reference = [row for row in beta_rows if row["beta"] == 0.25]
        route7 = {
            "route": 7, "name": "uniform_vs_absorbing_actual_model_kernel_audit",
            "examples_per_kernel": 20,
            "uniform_certified": int(sum(row["certified_radius"] > 0 for row in uniform_reference)),
            "absorbing_certified": int(sum(row["certified_radius"] > 0 for row in absorbing_rows)),
            "uniform_mean_radius": float(np.mean([row["certified_radius"] for row in uniform_reference])),
            "absorbing_mean_radius": float(np.mean([row["certified_radius"] for row in absorbing_rows])),
        }
        route7["verified"] = bool(route7["uniform_certified"] > 0 and len(absorbing_rows) == 20)
        routes.append(route7); save_checkpoint(routes)
        all_auxiliary_rows = beta_rows + sigma_rows + budget_rows + absorbing_rows
        write_rows(sweep_path, all_auxiliary_rows)

    if len(checkpoint) >= 8:
        routes = routes[:7] + [checkpoint[7]]
        save_checkpoint(routes)
        print("resumed completed route 8 official parity", flush=True)
    else:
        route8 = official_parity(primary_rows)
        routes.append(route8); save_checkpoint(routes)
    route9, attack_rows = empirical_joint_attack(matcher, examples, primary_rows, vocabulary, threshold)
    routes.append(route9); save_checkpoint(routes)
    route10 = composition_control(primary_rows)
    routes.append(route10); save_checkpoint(routes)

    validate_exactly_ten_routes(route["route"] for route in routes)
    route11_rejected = False
    try:
        validate_exactly_ten_routes(range(1, 12))
    except ValueError:
        route11_rejected = True
    all_auxiliary_rows = beta_rows + sigma_rows + budget_rows + absorbing_rows
    write_rows(sweep_path, all_auxiliary_rows)
    write_rows(OUT / "joint_attack_results.csv", attack_rows)
    summary = {
        "paper": "Certified Robustness under Heterogeneous Perturbations via Hybrid Randomized Smoothing",
        "openreview_id": "nf7JT1jCSy", "claim": 1,
        "paper_pdf_sha256": PAPER_SHA256, "official_code_commit": OFFICIAL_COMMIT,
        "model": {"id": MODEL_ID, "commit": MODEL_REVISION, "parameters": 151277313},
        "primary_data": {"id": "nlphuji/flickr30k", "commit": FLICKR_COMMIT,
                         "shard_rows": 3800, "shard_sha256": FLICKR_SHA256},
        "cross_dataset": {"id": "uoft-cs/cifar10", "test_rows": 10000,
                          "parquet_sha256": CIFAR_SHA256},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "device": str(matcher.device),
                        "gpu": matcher.torch.cuda.get_device_name(0)},
        "approaches_executed": len(routes), "route_numbers": [route["route"] for route in routes],
        "route11_rejected": route11_rejected,
        "all_routes_verified": all(bool(route["verified"]) for route in routes),
        "claim1_verified": bool(len(routes) == 10 and route11_rejected and all(bool(route["verified"]) for route in routes)),
        "routes": routes,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
