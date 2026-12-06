"""Build or check the release using sealed records. This module does no scoring."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median, mean

REVISION = "67fb7f6ca2dec0365b63a7454ffb57b3138b6875"
STUDY = "rd4ad-serialized-calibration-matrix-v1"
RANK = "tile_auroc tile_ap image_auroc image_ap pixel_auroc pixel_ap aupro_30".split()
METRICS = RANK + "tile_recall false_alarms_per_1000 dice iou grade_agreement points_error_mean defect_count_error_mean".split()
RESOURCES = "fit_minutes bundle_mb peak_ram_gb peak_vram_gb ms_per_tile_cuda ms_per_tile_cpu coreset_seconds bank_size coreset_ratio iterations iters_per_second n_train_tiles".split()
COUNTS = "tp fp tn fn positive negative predicted count recall precision f1 specificity false_alarms_per_1000".split()
ROLL = "frames defects_pred defects_gt points_pred points_gt points_per_100_pred points_per_100_gt grade_pred grade_gt".split()
MASK = "pixels before after intersection changed_frames changed_pixels symmetric_difference_area added_pixels removed_pixels changed_fraction signed_area_change absolute_area_change relative_area_change prediction_iou prediction_dice frames changed_frame_fraction".split()
DEFECTS = "original corrected ground_truth signed_change absolute_change closing min_area_px".split()
CAL = "tau target_far n_val_tiles low_confidence score".split()
STATUS = {"methodology_passed", "review_required"}
FINITE = "saved tensors finite"
FLAGGED = "nonfinite saved state"
PROFILE = re.compile(r"results/(mvtec|raw_fabrid|zju_leaper|aitex)/(per_fabric|per_group|unified|held_out)/(patchcore|rd4ad)(?:_[a-z0-9]+)?/([a-zA-Z0-9_]+)\.json")
FABRIC = re.compile(r"carpet|grid|leather|tile|wood|Rollo[1-7]A|pattern(?:[1-9]|1[0-9])")
CONFIG = re.compile(r"configs/[a-z0-9_/]+\.yaml")
HEX = re.compile(r"[a-f0-9]{64}")
ENV = {
    "NVIDIA GeForce RTX 5060 Ti / 3.12.3 / 2.11.0+cu128 / 12.8": "local-rtx-5060-ti",
    "Tesla T4 / 3.13.16 / 2.11.0+cu130 / 13.0": "kaggle-t4",
    "Tesla T4 on Kaggle (reported)": "kaggle-t4-reported",
}
DISCREPANCIES = {
    "per_fabric/rd4ad/pattern13", "per_fabric/rd4ad/pattern15", "per_fabric/rd4ad/pattern4",
    "held_out/rd4ad/pattern15_held_out", "per_group/rd4ad/group4", "unified/rd4ad/unified",
}
DATA_FILES = {
    "historical-original.jsonl", "corrected-rd4ad.jsonl", "final-comparative.jsonl",
    "historical-discrepancies.json", "numerical-warnings.json", "science-summary.json",
    "matched-headlines.csv", "paired-ablations.csv", "grading.csv",
}
PACKAGE_FILES = DATA_FILES | {"README.md", "release.py", "manifest.json", "operating-point-effects.png"}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_lines(path, values):
    with path.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def write_csv(path, values):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def numbers(source, keys):
    result = {}
    for key in keys:
        if key in source:
            value = source[key]
            require(value is None or type(value) in (int, float) and math.isfinite(value), key)
            result[key] = value
    return result


def select_calibration(source):
    result = numbers(source, CAL[:3])
    require(type(source["low_confidence"]) is bool and source["score"] == "heatmap_max", "calibration")
    return result | {"low_confidence": source["low_confidence"], "score": "heatmap_max"}


def measurement(source):
    result = {"metrics": numbers(source, METRICS)}
    result["test_tiles"] = {"normal": source["n_test_good"], "defective": source["n_test_defect"]}
    require(all(type(value) is int and value >= 0 for value in result["test_tiles"].values()), "test tile denominators")
    for key in ("detection", "image_detection"):
        if key in source:
            result[key] = numbers(source[key], COUNTS)
    if "pixels_against_ground_truth" in source:
        result["pixels_against_ground_truth"] = numbers(source["pixels_against_ground_truth"], ("tp", "fp", "fn"))
    if "by_fabric" in source:
        result["by_fabric"] = {}
        for fabric, values in sorted(source["by_fabric"].items()):
            require(FABRIC.fullmatch(fabric), "fabric identifier")
            result["by_fabric"][fabric] = numbers(values, METRICS)
    if "rolls" in source:
        result["rolls"] = {}
        for roll, values in sorted(source["rolls"].items()):
            require(FABRIC.fullmatch(roll), "roll identifier")
            grades = {key: values[key] for key in ("grade_pred", "grade_gt")}
            require(set(grades.values()) <= {"A", "B", "C", "Reject"}, "roll grade")
            result["rolls"][roll] = numbers(values, ROLL[:-2]) | grades
    return result


def original_record(profile, entry):
    match = PROFILE.fullmatch(profile)
    require(match and CONFIG.fullmatch(entry["config"]), "ledger identifier")
    dataset, regime, method, unit = match.groups()
    root = Path(entry["archive_root"])
    require(entry["result_verified"] and entry["model_verified"], "original evidence verification")
    result_path = root / profile
    source = read(result_path)
    source_calibration = root / entry["bundle"] / "calibration.json"
    calibration = read(source_calibration)
    lineage = {
        "original_result_sha256": digest(result_path),
        "original_model_sha256": entry["bundle_hashes"]["model.pt"],
        "original_calibration_sha256": digest(source_calibration),
        "config_sha256": entry["config_sha256"],
        "split_manifest_sha256": entry["manifest_sha256"],
    }
    require(lineage["original_result_sha256"] == entry["result_sha256"], "original result digest")
    require(lineage["original_calibration_sha256"] == entry["bundle_hashes"]["calibration.json"], "original calibration digest")
    require(all(HEX.fullmatch(value) for value in lineage.values()), "lineage digest format")
    require(entry["source_commit"] == REVISION and source["git_commit"] in {REVISION, REVISION[:7]}, "frozen revision")
    require((source["dataset"], source["regime"], source["method"]) == (dataset, regime, method), "original attribution")
    require(source["tau"] == calibration["tau"], "original threshold")
    require(entry["execution_owner"] in "ABC" and entry["original_owner"] in "ABC", "original owner")
    require(entry["stage"] in {"gate", "study", "ablation"}, "original stage")
    require(entry["queue"] in {"gate", "standard", "mini", "zju_full"}, "original queue")
    return {
        "profile": profile, "dataset": dataset, "regime": regime, "method": method, "unit": unit,
        "configuration": entry["config"], "stage": entry["stage"], "queue": entry["queue"],
        "planned_owner": entry["original_owner"], "execution_owner": entry["execution_owner"],
        "environment": ENV[entry["execution_environment"]], "fit_seed": entry["fit_seed"],
        "split_seed": entry["split_seed"], "lineage": lineage, "source_revision": REVISION,
        "numerical_status": entry["numerical_status"] if method == "rd4ad" else None,
        "calibration": select_calibration(calibration),
        "measurement": measurement(source), "historical_resources": numbers(source, RESOURCES),
    }


def corrected_record(original, directory, entry, comparative, comparison):
    profile = original["profile"]
    run = directory / "corrected" / Path(profile.removeprefix("results/")).with_suffix("")
    source = read(run / "result.json")
    seal = read(run / "seal.json")
    calibration_sha = digest(run / "calibration.json")
    require(digest(run / "result.json") == seal["files"]["result.json"], "corrected result seal")
    require(calibration_sha == seal["files"]["calibration.json"], "corrected calibration seal")
    require(source["profile"] == entry["id"] == comparative["profile"] == comparison["profile"] == profile, "corrected identity")
    require(source["study"] == STUDY and source["status"] in STATUS, "correction status")
    require(source["status"] == comparative["state"] == comparison["state"], "correction status cross-check")
    require(source["source"] in {"matrix-inference", "verified-pilot-evidence"}, "correction evidence type")
    require(bool(entry["reuse_pilot"]) == (source["source"] == "verified-pilot-evidence"), "pilot lineage")
    require(original["execution_owner"] == entry["execution_owner"] == comparison["execution_owner"], "corrected owner")
    require(original["stage"] == entry["stage"] == comparison["stage"], "corrected stage")
    require(original["numerical_status"] == source["numerical_status"] == comparison["numerical_status"], "corrected warning")
    hashes = original["lineage"]
    require(hashes["original_result_sha256"] == comparative["original_sha256"] == source["lineage"]["files"][entry["result"]], "retained original lineage")
    require(hashes["original_model_sha256"] == source["lineage"]["files"][str(Path(entry["bundle"]) / "model.pt")], "retained model identity")
    require(source["lineage"]["manifest_sha256"] == hashes["split_manifest_sha256"], "split lineage")
    require(source["protocol_sha256"] == seal["protocol_sha256"], "correction protocol identity")
    calibration = select_calibration(source["corrected_calibration"])
    require(calibration == select_calibration(read(run / "calibration.json")), "corrected calibration agreement")
    require(calibration["tau"] == float(comparison["threshold_corrected"]), "corrected threshold agreement")
    require(calibration["low_confidence"] == (comparison["low_confidence"] == "True"), "corrected confidence agreement")
    require(original["calibration"]["tau"] == source["calibration_comparison"]["original_tau"] == float(comparison["threshold_original"]), "historical threshold agreement")
    historical = measurement(source["historical"])
    before = measurement(source["reproduced_original_threshold"])
    after = measurement(source["corrected_threshold"])
    require(historical == original["measurement"], "historical metric agreement")
    require(after == measurement(comparative["result"]), "mixed view agreement")
    require(historical["test_tiles"] == before["test_tiles"] == after["test_tiles"], "test tile population")
    for field in ("metrics", "by_fabric"):
        pairs = [(before[field], after[field])] if field == "metrics" else [
            (values, after[field][fabric]) for fabric, values in before.get(field, {}).items()
        ]
        for left, right in pairs:
            require(numbers(left, RANK) == numbers(right, RANK), "ranking changed between local thresholds")
    comp = source["comparison"]
    effects = {
        "tile_flips": numbers(comp["tile_flips"], ("normal_to_anomalous", "anomalous_to_normal", "total")),
        "frame_flips": numbers(comp["frame_flips"], ("normal_to_anomalous", "anomalous_to_normal", "total")),
        "mask": numbers(comp["mask_changes"], MASK), "components": numbers(comp["defects"], DEFECTS),
        "dice_delta": comp["dice_delta"], "iou_delta": comp["iou_delta"],
    }
    for key in ("tile_flips", "frame_flips"):
        values = effects[key]
        require(values["total"] == values["normal_to_anomalous"] + values["anomalous_to_normal"], "flip counts")
    mask = effects["mask"]
    require(mask["changed_pixels"] == mask["before"] + mask["after"] - 2 * mask["intersection"], "mask count identity")
    require(mask["changed_pixels"] == mask["added_pixels"] + mask["removed_pixels"], "mask additions and removals")
    require(math.isclose(mask["changed_fraction"], mask["changed_pixels"] / mask["pixels"], abs_tol=1e-12), "mask changed fraction")
    for phase in (before, after):
        for key in ("detection", "image_detection"):
            verify_confusion(phase[key])
        require(phase["test_tiles"]["normal"] == phase["detection"]["negative"], "normal tile denominator")
        require(phase["test_tiles"]["defective"] == phase["detection"]["positive"], "defect tile denominator")
        require(phase["metrics"]["tile_recall"] == phase["detection"]["recall"], "recall consistency")
        require(phase["metrics"]["false_alarms_per_1000"] == phase["detection"]["false_alarms_per_1000"], "false-alarm consistency")
        tp, fp, fn = (phase["pixels_against_ground_truth"][key] for key in ("tp", "fp", "fn"))
        for key, value in (("dice", fraction(2 * tp, 2 * tp + fp + fn)), ("iou", fraction(tp, tp + fp + fn))):
            require(close(phase["metrics"][key], value), "local overlap consistency")
    for prefix, phase in (("reproduced_", before), ("corrected_", after)):
        for key, value in phase["metrics"].items():
            cell = comparison[prefix + key]
            require(close(value, float(cell) if cell else None), "comparison CSV metric agreement")
    for key, field in {"tile_flips_total": effects["tile_flips"]["total"],
                       "mask_changes_changed_pixels": mask["changed_pixels"],
                       "defects_corrected": effects["components"]["corrected"]}.items():
        require(float(comparison[key]) == field, "comparison CSV effect agreement")
    return {
        "profile": profile, "dataset": original["dataset"], "regime": original["regime"], "method": "rd4ad",
        "configuration": original["configuration"], "original_execution_owner": original["execution_owner"],
        "original_environment": original["environment"], "correction_environment": "local-rtx-5060-ti",
        "lineage": hashes | {
            "corrected_calibration_sha256": calibration_sha, "corrected_result_sha256": seal["files"]["result.json"],
            "correction_protocol_sha256": seal["protocol_sha256"],
            "validation_rows_sha256": source["validation_rows_sha256"], "test_rows_sha256": source["test_rows_sha256"],
        },
        "numerical_status": original["numerical_status"], "historical_reproduction_status": source["status"],
        "correction_source": source["source"], "original_calibration": original["calibration"],
        "corrected_calibration": calibration, "historical": historical, "local_original_threshold": before,
        "local_corrected_threshold": after, "effects": effects,
    }


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def close(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def verify_confusion(row):
    tp, fp, tn, fn = (row[key] for key in ("tp", "fp", "tn", "fn"))
    require(min(tp, fp, tn, fn) >= 0, "negative confusion count")
    require(tuple(row[key] for key in ("positive", "negative", "predicted", "count")) ==
            (tp + fn, tn + fp, tp + fp, tp + fp + tn + fn), "confusion denominators")
    for key, expected in (
        ("recall", fraction(tp, tp + fn)), ("precision", fraction(tp, tp + fp)),
        ("f1", fraction(2 * tp, 2 * tp + fp + fn)), ("specificity", fraction(tn, tn + fp)),
        ("false_alarms_per_1000", fraction(1000 * fp, tn + fp)),
    ):
        # The retained evaluator emits zero for undefined recall/precision/F1.
        if expected is None and key in {"recall", "precision", "f1"}:
            require(row[key] in (None, 0), "degenerate confusion metric")
        else:
            require(close(row[key], expected), "confusion metric " + key)


def diagnostics(directory, corrections):
    exported = []
    for source in read(directory / "reports/historical-review-diagnostics.json"):
        profile = source["profile"]
        correction = corrections[profile]
        require(source["matching_population"] is True and correction["historical_reproduction_status"] == "review_required", "diagnostic population")
        require(source["numerical_status"] == correction["numerical_status"], "diagnostic numerical status")
        require(set(source["both_operating_thresholds"]) ==
                {correction["original_calibration"]["tau"], correction["corrected_calibration"]["tau"]}, "diagnostic thresholds")
        fields = []
        for key, evidence in sorted(source["fields"].items()):
            require(re.fullmatch(r"(?:by_fabric\.pattern[0-9]+\.)?(?:image_ap|image_auroc|tile_ap|false_alarms_per_1000|false_positive_tiles|tile_precision)", key), "diagnostic field")
            ranking = key.split(".")[-1] in RANK
            require(evidence["pass"] is False and evidence["tolerance"] == (0.0001 if ranking else 0), "diagnostic tolerance")
            require(close(evidence["reproduced"] - evidence["historical"], evidence["delta"]) and abs(evidence["delta"]) > evidence["tolerance"], "diagnostic magnitude")
            field = {"field": key, **numbers(evidence, ("historical", "reproduced", "delta", "tolerance"))}
            if ranking:
                field["local_rank_sensitivity"] = numbers(source["ranking_support"][key], (
                    "positive", "negative", "exact_cross_label_adjacent_ties", "cross_label_adjacent_score_gaps_le_1e_5",
                    "causal_threshold_delta", "net_pair_ordering_equivalent_change",
                ))
                require(field["local_rank_sensitivity"]["causal_threshold_delta"] == 0, "diagnostic local ranking parity")
            fields.append(field)
        exported.append({
            "profile": profile, "numerical_status": correction["numerical_status"], "fields": fields,
            "historical_environment": correction["original_environment"], "local_environment": "local-rtx-5060-ti",
            "original_threshold": correction["original_calibration"]["tau"],
            "corrected_threshold": correction["corrected_calibration"]["tau"],
            "local_original_threshold_tile_counts": numbers(source["original_threshold_tile_counts"], COUNTS),
            "local_corrected_threshold_tile_counts": numbers(source["corrected_threshold_tile_counts"], COUNTS),
            "matching_model_and_split_fingerprints": True, "matching_test_population": True,
            "historical_per_example_scores_available": False, "cause": "unresolved",
            "local_normal_boundary_margins": {
                side: numbers(source["local_boundary"][side], ("peak_minus_tau",))
                for side in ("nearest_normal_below_or_equal", "nearest_normal_above")
                if source.get("local_boundary", {}).get(side)
            },
        })
    exported.sort(key=lambda row: row["profile"])
    require({r["profile"].removeprefix("results/zju_leaper/").removesuffix(".json") for r in exported} == DISCREPANCIES
            and len(exported) == 6, "exact historical review cases")
    require(sum("local_rank_sensitivity" in f for row in exported for f in row["fields"]) == 7, "ranking field count")
    return exported


def numerical_inventory(original_dir, directory, ledger):
    audit = read(original_dir / "numerical-master.json")
    warnings = {row["profile"]: row for row in rows(directory / "reports/numerical-warnings.csv")}
    exported = []
    for profile, entry in sorted(ledger.items()):
        issues = audit[profile]["issues"]
        require(issues == entry["saved_tensor_issues"], "numerical ledger agreement")
        if not issues:
            require(entry["numerical_status"] == FINITE, "finite declaration")
            continue
        require(entry["numerical_status"] == FLAGGED, "numerical declaration")
        tensors = []
        for issue in issues:
            require(re.fullmatch(r"[A-Za-z0-9_.]+\.running_var", issue["tensor"]), "tensor allowlist")
            require(issue["dtype"] == "torch.float16", "tensor dtype")
            tensors.append({"tensor": issue["tensor"], **numbers(issue, ("nan", "posinf", "neginf"))})
        row = warnings[profile]
        require(len(tensors) == int(row["tensors"]) and sum(t["posinf"] for t in tensors) == int(row["positive_inf"]), "warning table agreement")
        require(all(t["nan"] == t["neginf"] == 0 for t in tensors), "unexpected non-finite type")
        require(HEX.fullmatch(row["original_model_sha256"]), "warning model hash")
        exported.append({"profile": profile, "original_model_sha256": row["original_model_sha256"], "tensors": tensors})
    require((len(exported), sum(len(r["tensors"]) for r in exported),
             sum(t["posinf"] for r in exported for t in r["tensors"])) == (26, 51, 4490), "numerical totals")
    return exported



def aggregate(corrections):
    def summarize(group):
        return {
            "profiles": len(group),
            "threshold_increased": sum(r["corrected_calibration"]["tau"] > r["original_calibration"]["tau"] for r in group),
            "threshold_decreased": sum(r["corrected_calibration"]["tau"] < r["original_calibration"]["tau"] for r in group),
            "profiles_with_tile_flips": sum(r["effects"]["tile_flips"]["total"] > 0 for r in group),
            "profiles_with_mask_changes": sum(r["effects"]["mask"]["changed_pixels"] > 0 for r in group),
            "profiles_with_component_count_changes": sum(r["effects"]["components"]["signed_change"] != 0 for r in group),
            "tile_flips": sum(r["effects"]["tile_flips"]["total"] for r in group),
            "normal_to_anomalous": sum(r["effects"]["tile_flips"]["normal_to_anomalous"] for r in group),
            "anomalous_to_normal": sum(r["effects"]["tile_flips"]["anomalous_to_normal"] for r in group),
            "dice_increased": sum(r["effects"]["dice_delta"] > 0 for r in group),
            "dice_decreased": sum(r["effects"]["dice_delta"] < 0 for r in group),
            "iou_increased": sum(r["effects"]["iou_delta"] > 0 for r in group),
            "iou_decreased": sum(r["effects"]["iou_delta"] < 0 for r in group),
            "review_required": sum(r["historical_reproduction_status"] == "review_required" for r in group),
            "low_confidence": sum(r["corrected_calibration"]["low_confidence"] for r in group),
            "median_abs_relative_threshold_change_percent": median(
                100 * abs((r["corrected_calibration"]["tau"] - r["original_calibration"]["tau"]) /
                          r["original_calibration"]["tau"]) for r in group
            ),
        }

    all_rows = list(corrections.values())
    groups = {"all": summarize(all_rows)}
    groups["by_dataset"] = {key: summarize([r for r in all_rows if r["dataset"] == key])
                            for key in ("mvtec", "raw_fabrid", "zju_leaper")}
    groups["by_numerical_status"] = {key: summarize([r for r in all_rows if r["numerical_status"] == key])
                                    for key in (FLAGGED, FINITE)}
    result = groups["all"]
    require(tuple(result[k] for k in ("profiles", "threshold_increased", "threshold_decreased",
            "profiles_with_tile_flips", "profiles_with_mask_changes", "profiles_with_component_count_changes",
            "tile_flips", "normal_to_anomalous", "anomalous_to_normal", "dice_increased", "dice_decreased",
            "iou_increased", "iou_decreased", "review_required", "low_confidence")) ==
            (71, 38, 33, 24, 66, 31, 8113, 6883, 1230, 26, 34, 26, 34, 6, 27), "independent scientific totals")
    require([(g["profiles"], g["tile_flips"], g["profiles_with_mask_changes"]) for g in groups["by_dataset"].values()] ==
            [(5, 0, 5), (31, 1803, 29), (35, 6310, 32)], "dataset totals")
    require([(g["profiles_with_tile_flips"], g["profiles_with_mask_changes"], g["review_required"])
             for g in groups["by_numerical_status"].values()] == [(20, 25, 3), (4, 41, 3)], "numerical subgroups")
    return groups


def matched_tables(original_dir, originals, corrections):
    result = []
    metrics = ("tile_auroc", "image_auroc", "pixel_auroc", "aupro_30", "tile_recall", "false_alarms_per_1000")
    groups = {}
    for dataset, filename, unit, count in (
        ("raw_fabrid", "raw-matched-regimes.csv", "roll", 7),
        ("zju_leaper", "zju-matched-regimes.csv", "pattern", 19),
    ):
        source = rows(original_dir / filename)
        for row in source:
            key = row["path"]
            historical = originals[key]
            require(historical["stage"] != "ablation", "headline includes ablation")
            name = row[unit]
            if name.isdigit():
                name = f"pattern{name}"
            require(FABRIC.fullmatch(name), "matched unit")
            mixed = corrections[key]["local_corrected_threshold"] if key in corrections else historical["measurement"]
            original = historical["measurement"]
            before = original["by_fabric"][name] if "by_fabric" in original else original["metrics"]
            after = mixed["by_fabric"][name] if "by_fabric" in mixed else mixed["metrics"]
            for metric in metrics:
                cell = row[metric]
                require(close(before.get(metric), float(cell) if cell else None), "matched original metric")
            k = (dataset, row["method"], row["regime"], "all_matched")
            groups.setdefault(k, []).append((name, before, after, row["test_tiles_sha256"]))
            if dataset == "zju_leaper" and name in {"pattern3", "pattern7", "pattern12", "pattern15", "pattern19"}:
                groups.setdefault(k[:3] + ("five_held_out_patterns",), []).append((name, before, after, row["test_tiles_sha256"]))
        require(len({row[unit] for row in source}) == count, "matched population size")
    for (dataset, method, regime, population), group in groups.items():
        if population != "all_matched":
            continue
        for name, _, _, fingerprint in group:
            counterparts = [r[3] for k, values in groups.items()
                            if k[0] == dataset and k[3] == population
                            for r in values if r[0] == name]
            require(set(counterparts) == {fingerprint}, "matched test fingerprint")
    # The archive publishes held-out ZJU comparisons in a separate table.
    for row in rows(original_dir / "zju-held-out-comparisons.csv"):
        key = row["held_out_path"]
        name = row["pattern"]
        if name.isdigit():
            name = f"pattern{name}"
        require(FABRIC.fullmatch(name) and row["same_test_tiles"] == "True", "held-out split parity")
        before = originals[key]["measurement"]["metrics"]
        after = corrections[key]["local_corrected_threshold"]["metrics"] if key in corrections else before
        groups.setdefault(("zju_leaper", row["method"], "held_out", "five_held_out_patterns"), []).append((name, before, after, None))
    for (dataset, method, regime, population), group in sorted(groups.items()):
        expected = 7 if dataset == "raw_fabrid" else 5 if population == "five_held_out_patterns" else 19
        require(len(group) == len({row[0] for row in group}) == expected, "duplicate or missing matched unit")
        for phase, index in (("historical", 1), ("mixed_protocol", 2)):
            values = {key: [row[index].get(key) for row in group if row[index].get(key) is not None] for key in metrics}
            result.append(dict(dataset=dataset, method=method, regime=regime, population=population,
                               view=phase, units=len(group), **{k: mean(v) if v else None for k, v in values.items()}))
    return result


def ablation_tables(originals, corrections):
    result = []
    variants = {"patchcore_cr1", "patchcore_cr25", "patchcore_n50", "patchcore_n200",
                "patchcore_ov32", "patchcore_res256", "rd4ad_it1k", "rd4ad_ov32", "rd4ad_res256"}
    metrics = ("image_auroc", "tile_auroc", "aupro_30", "tile_recall", "false_alarms_per_1000")
    groups = {}
    for profile, row in originals.items():
        path = Path(profile)
        variant = path.parent.name
        if variant not in variants:
            continue
        baseline_key = str(path.parent.parent / row["method"] / path.name)
        baseline = originals[baseline_key]
        require(row["stage"] == "ablation" and baseline["stage"] == "study", "ablation lineage")
        for phase in ("historical", "mixed_protocol"):
            after = row["measurement"]["metrics"] if phase == "historical" or profile not in corrections else corrections[profile]["local_corrected_threshold"]["metrics"]
            before = baseline["measurement"]["metrics"] if phase == "historical" or baseline_key not in corrections else corrections[baseline_key]["local_corrected_threshold"]["metrics"]
            groups.setdefault((row["dataset"], row["method"], variant, phase), []).append({
                key: after[key] - before[key] if after.get(key) is not None and before.get(key) is not None else None
                for key in metrics
            } | {"bank": row["historical_resources"].get("bank_size", 0) - baseline["historical_resources"].get("bank_size", 0)})
    for (dataset, method, variant, phase), group in sorted(groups.items()):
        require(len(group) == (5 if dataset == "zju_leaper" else 7), "ablation population")
        result.append(dict(dataset=dataset, method=method, variant=variant, view=phase, pairs=len(group),
                           hardware_confounded=dataset == "zju_leaper",
                           changed_tiling=variant.endswith(("res256", "ov32")),
                           **{f"mean_delta_{k}": mean(v) if (v := [r[k] for r in group if r[k] is not None]) else None for k in metrics},
                           mean_delta_bank_patches=mean(r["bank"] for r in group) if method == "patchcore" else None))
    return result


def render(directory, summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    mapping = summary["correction_effects"]["by_dataset"]
    labels = ("MVTec AD", "RAW-FABRID", "ZJU-Leaper")
    data = list(mapping.values())
    fig, panels = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    x = range(len(labels))
    for offset, (key, label, color) in enumerate((
        ("profiles_with_tile_flips", "Tile decisions", "#2b6f9f"),
        ("profiles_with_mask_changes", "Cleaned masks", "#b46528"),
        ("profiles_with_component_count_changes", "Component counts", "#448061"),
    )):
        bars = panels[0].bar([v + (offset - 1) * 0.24 for v in x], [r[key] for r in data],
                            width=0.23, color=color, label=label)
        panels[0].bar_label(bars, fontsize=8, padding=1)
    panels[0].set(xticks=x, xticklabels=[f"{label}\n(n={r['profiles']})" for label, r in zip(labels, data)],
                  ylabel="Profiles with changes", ylim=(0, 37))
    panels[0].legend(frameon=False, loc="upper left", fontsize=8)
    counts = [r["tile_flips"] for r in data]
    bars = panels[1].bar(x, counts, color="#2b6f9f", width=0.5)
    panels[1].bar_label(bars, labels=[f"{n:,}" for n in counts], padding=3)
    panels[1].set(xticks=x, xticklabels=labels, ylabel="Tile-decision flips", ylim=(0, 7300))
    fig.suptitle("Effects of threshold correction on fixed local RD4AD outputs", fontsize=13)
    fig.savefig(directory / "operating-point-effects.png", dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def build(original_dir, directory, out, figure):
    inventory = read(original_dir / "master-private.json")
    require(len(inventory) == 185, "canonical ledger count")
    inactive = sorted(key for key, row in inventory.items() if not row["active"])
    require(len(inactive) == 14 and all(k.startswith("results/aitex/") and PROFILE.fullmatch(k) for k in inactive), "AITEX exclusion")
    originals = {key: original_record(key, row) for key, row in sorted(inventory.items()) if row["active"]}
    require(Counter(r["method"] for r in originals.values()) == {"patchcore": 100, "rd4ad": 71}, "method coverage")
    require(Counter(r["execution_owner"] for r in originals.values()) == {"A": 67, "B": 93, "C": 11}, "execution ownership")
    ledgers = read(directory / "ledger.json")
    ledger = {row["id"]: row for row in ledgers}
    require(len(ledgers) == len(ledger) == 71, "correction ledger uniqueness")
    require(set(ledger) == {key for key, row in originals.items() if row["method"] == "rd4ad"}, "correction coverage")
    view = read(directory / "reports/comparative-view.json")
    comparative = {r["profile"]: r for r in view["profiles"]}
    require(view["study"] == STUDY and len(view["profiles"]) == len(comparative) == 171 and set(comparative) == set(originals), "comparative coverage")
    source_rows = rows(directory / "reports/comparison.csv")
    comparison = {row["profile"]: row for row in source_rows}
    require(len(source_rows) == len(comparison) == 71 and set(comparison) == set(ledger), "comparison coverage")
    corrections = {key: corrected_record(originals[key], directory, entry, comparative[key], comparison[key])
                   for key, entry in sorted(ledger.items())}
    require(Counter(r["correction_source"] for r in corrections.values()) ==
            {"matrix-inference": 69, "verified-pilot-evidence": 2}, "pilot reuse")
    require(Counter(r["historical_reproduction_status"] for r in corrections.values()) ==
            {"methodology_passed": 65, "review_required": 6}, "correction dispositions")
    mixed = []
    for key, historical in originals.items():
        recorded = comparative[key]
        require(historical["lineage"]["original_result_sha256"] == recorded["original_sha256"], "comparative lineage")
        if key in corrections:
            row = corrections[key]
            require(recorded["label"] == "RD4AD recalibrated", "comparative correction label")
            mixed.append({"profile": key, "method": "rd4ad", "environment": row["correction_environment"],
                          "measurement_protocol": "serialized_calibration_correction",
                          "historical_reproduction_status": row["historical_reproduction_status"],
                          "numerical_status": row["numerical_status"], "calibration": row["corrected_calibration"],
                          "measurement": row["local_corrected_threshold"]})
        else:
            require(recorded["label"] == "PatchCore original" and recorded["state"] == "historical" and
                    measurement(recorded["result"]) == historical["measurement"], "unchanged PatchCore result")
            mixed.append({"profile": key, "method": "patchcore", "environment": historical["environment"],
                          "measurement_protocol": "historical_original", "historical_reproduction_status": None,
                          "numerical_status": None, "calibration": historical["calibration"], "measurement": historical["measurement"]})

    warnings = numerical_inventory(original_dir, directory, ledger)
    require({r["profile"] for r in warnings} == {key for key, r in corrections.items() if r["numerical_status"] == FLAGGED}, "warning coverage")
    for warning in warnings:
        require(warning["original_model_sha256"] == originals[warning["profile"]]["lineage"]["original_model_sha256"], "warning model identity")
    reviews = diagnostics(directory, corrections)
    require({r["profile"] for r in reviews} == {key for key, r in corrections.items()
                                               if r["historical_reproduction_status"] == "review_required"}, "review coverage")
    grading = []
    for key, row in corrections.items():
        before = row["local_original_threshold"].get("rolls", {})
        after = row["local_corrected_threshold"].get("rolls", {})
        require(set(before) == set(after), "grading population")
        for roll, original in before.items():
            changed = after[roll]
            require(original["frames"] == changed["frames"] and original["grade_gt"] == changed["grade_gt"], "grading lineage")
            grading.append({"profile": key, "roll": roll, "frames": original["frames"], "reference_grade": original["grade_gt"],
                            "local_original_grade": original["grade_pred"], "local_corrected_grade": changed["grade_pred"],
                            "reference_components": original["defects_gt"], "local_original_components": original["defects_pred"],
                            "local_corrected_components": changed["defects_pred"],
                            "reference_points_per_100": original["points_per_100_gt"],
                            "local_original_points_per_100": original["points_per_100_pred"],
                            "local_corrected_points_per_100": changed["points_per_100_pred"]})
    grades = [sum(r[k] == r["reference_grade"] for r in grading) for k in ("local_original_grade", "local_corrected_grade")]
    require((len(grading), *grades) == (49, 46, 47) and len(rows(directory / "reports/grading.csv")) == 49, "grade agreement")

    historical_status = read(original_dir / "status.json")
    terminal = read(directory / "runtime/status.json")
    require(historical_status["official_exit_codes"] == {"integration": 1, "summarize-check": 1, "summarize-generation": 0}, "historical exit records")
    require((terminal["state"], terminal["exit_code"], terminal["completed_profiles"], terminal["failed_profiles"],
             terminal["remaining_profiles"]) == ("finished_with_review", 1, 71, 0, 0), "terminal record")
    final = read(directory / "reports/final-summary.json")
    require(final["states"] == {"methodology_passed": 65, "review_required": 6}, "sealed final state")
    require(final["completed_at"] == terminal["updated_at"] == "2026-12-06T02:54:43+05:00", "correction completion time")
    run_wall = (datetime.fromisoformat(final["completed_at"]) - datetime.fromisoformat(terminal["started_at"])).total_seconds()
    require(run_wall == 20626, "correction wall-clock interval")
    summary = {
        "schema_version": 1, "historical_profiles": 171, "corrected_profiles": 71, "mixed_profiles": 171,
        "intentionally_inactive_profiles": inactive, "execution_ownership": {"A": 67, "B": 93, "C": 11},
        "historical_check_exit_codes": historical_status["official_exit_codes"],
        "correction_terminal": {"state": "finished_with_review", "exit_code": 1,
                                "started_at_pkt": terminal["started_at"], "completed_at_pkt": final["completed_at"],
                                "launch_to_completion_seconds": int(run_wall), "methodology_passed": 65,
                                "review_required": 6, "failed": 0, "remaining": 0, "pilot_reused": 2,
                                "additional_serialized_model_evaluations": 69},
        "calibration_correction_protocol": STUDY, "source_revision": REVISION,
        "correction_effects": aggregate(corrections),
        "grading": {"evaluated_roll_entries": len(grading), "local_original_matches": grades[0], "local_corrected_matches": grades[1]},
        "numerical": {"finite_rd4ad_models": 45, "flagged_rd4ad_models": 26, "tensors": 51, "positive_infinities": 4490},
        "raw_fabrid_unified_false_alarm_acceptance": {"min_per_1000": 5, "max_per_1000": 20, "met_by_either_historical_headline": False},
    }
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / "historical-original.jsonl", originals.values())
    write_lines(out / "corrected-rd4ad.jsonl", corrections.values())
    write_lines(out / "final-comparative.jsonl", mixed)
    write(out / "historical-discrepancies.json", reviews)
    write(out / "numerical-warnings.json", warnings)
    write(out / "science-summary.json", summary)
    write_csv(out / "matched-headlines.csv", matched_tables(original_dir, originals, corrections))
    write_csv(out / "paired-ablations.csv", ablation_tables(originals, corrections))
    write_csv(out / "grading.csv", grading)
    if figure:
        render(out, summary)


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def manifest(directory):
    require({p.name for p in directory.iterdir()} - {"__pycache__"} in (PACKAGE_FILES, PACKAGE_FILES - {"manifest.json"}), "package file scope")
    write(directory / "manifest.json", {
        "release": "loomguard-study-v1", "schema_version": 1, "source_revision": REVISION,
        "files": {name: {"sha256": digest(directory / name), "bytes": (directory / name).stat().st_size}
                  for name in sorted(PACKAGE_FILES - {"manifest.json"})},
    })


def exact_keys(row, keys):
    require(set(row) == set(keys.split()), "schema fields: " + keys)


def profile_schemas(original, correction, comparative):
    exact_keys(original, "profile dataset regime method unit configuration stage queue planned_owner execution_owner environment fit_seed split_seed lineage source_revision numerical_status calibration measurement historical_resources")
    exact_keys(comparative, "profile method environment measurement_protocol historical_reproduction_status numerical_status calibration measurement")
    match = PROFILE.fullmatch(original["profile"])
    require(match.groups() == tuple(original[key] for key in ("dataset", "regime", "method", "unit")), "profile labels")
    require(CONFIG.fullmatch(original["configuration"]) and original["source_revision"] == REVISION, "scientific config identity")
    exact_keys(original["lineage"], "original_result_sha256 original_model_sha256 original_calibration_sha256 config_sha256 split_manifest_sha256")
    require(all(HEX.fullmatch(value) for value in original["lineage"].values()), "historical lineage values")
    require(select_calibration(original["calibration"]) == original["calibration"] and
            select_calibration(comparative["calibration"]) == comparative["calibration"], "calibration schema")
    require(numbers(original["historical_resources"], RESOURCES) == original["historical_resources"], "resource schema")
    require(original["environment"] in ENV.values() and comparative["environment"] in ENV.values(), "environment schema")
    require(original["planned_owner"] in {"A", "B", "C"} and original["execution_owner"] in {"A", "B", "C"}, "owner schema")
    require(original["stage"] in {"gate", "study", "ablation"} and original["queue"] in {"gate", "standard", "mini", "zju_full"}, "stage or queue schema")
    require(original["method"] == comparative["method"], "comparative method")
    require(all(type(original[key]) is int for key in ("fit_seed", "split_seed")), "seed schema")
    if correction is None:
        require(comparative["measurement_protocol"] == "historical_original" and
                comparative["environment"] == original["environment"] and
                comparative["historical_reproduction_status"] is None and
                comparative["numerical_status"] is None and original["numerical_status"] is None, "historical view schema")
        return
    exact_keys(correction, "profile dataset regime method configuration original_execution_owner original_environment correction_environment lineage numerical_status historical_reproduction_status correction_source original_calibration corrected_calibration historical local_original_threshold local_corrected_threshold effects")
    require(correction["historical_reproduction_status"] in STATUS and
            correction["correction_source"] in {"matrix-inference", "verified-pilot-evidence"}, "correction status schema")
    require(original["numerical_status"] == correction["numerical_status"] and correction["numerical_status"] in {FINITE, FLAGGED}, "numerical status schema")
    for key in ("profile", "dataset", "regime", "method", "configuration"):
        require(original[key] == correction[key], "correction attribution")
    require(correction["original_execution_owner"] == original["execution_owner"] and
            correction["original_environment"] == original["environment"], "correction owner and environment")
    require(correction["correction_environment"] == comparative["environment"] == "local-rtx-5060-ti" and
            comparative["measurement_protocol"] == "serialized_calibration_correction", "corrected view schema")
    extra = "corrected_calibration_sha256 corrected_result_sha256 correction_protocol_sha256 validation_rows_sha256 test_rows_sha256"
    exact_keys(correction["lineage"], " ".join(original["lineage"]) + " " + extra)
    require(all(HEX.fullmatch(value) for value in correction["lineage"].values()) and
            all(correction["lineage"][key] == value for key, value in original["lineage"].items()), "corrected lineage values")
    effects = correction["effects"]
    exact_keys(effects, "tile_flips frame_flips mask components dice_delta iou_delta")
    nested = {"tile_flips": ("normal_to_anomalous", "anomalous_to_normal", "total"),
              "frame_flips": ("normal_to_anomalous", "anomalous_to_normal", "total"),
              "mask": MASK, "components": DEFECTS}
    for key, fields in nested.items():
        require(numbers(effects[key], fields) == effects[key], "correction effect schema")
    numbers(effects, ("dice_delta", "iou_delta"))


def check(directory):
    require({p.name for p in directory.iterdir()} == PACKAGE_FILES, "public namespace file allowlist")
    m = read(directory / "manifest.json")
    require(set(m["files"]) == PACKAGE_FILES - {"manifest.json"} and m["source_revision"] == REVISION, "manifest scope")
    for name, values in m["files"].items():
        path = directory / name
        require(path.is_file() and not path.is_symlink(), "regular package files")
        require(values == {"sha256": digest(path), "bytes": path.stat().st_size}, "manifest mismatch " + name)
    histories, corrections, mixed = [json_lines(directory / name) for name in (
        "historical-original.jsonl", "corrected-rd4ad.jsonl", "final-comparative.jsonl")]
    h, c, f = [{row["profile"]: row for row in view} for view in (histories, corrections, mixed)]
    require((len(histories), len(h), len(corrections), len(c), len(mixed), len(f)) == (171, 171, 71, 71, 171, 171), "public coverage")
    require(set(h) == set(f) and set(c) == {key for key, r in h.items() if r["method"] == "rd4ad"}, "public joins")
    require(Counter(r["execution_owner"] for r in h.values()) == {"A": 67, "B": 93, "C": 11}, "public ownership")
    for key, row in h.items():
        require(PROFILE.fullmatch(key) and "aitex/" not in key, "public profile ID")
        require(row["measurement"] == measurement_for_check(row["measurement"]), "historical measurement schema")
        other = f[key]
        profile_schemas(row, c.get(key), other)
        if key in c:
            correction = c[key]
            require(correction["historical"] == row["measurement"] and correction["original_calibration"] == row["calibration"], "public historical lineage")
            for field in ("local_original_threshold", "local_corrected_threshold"):
                require(correction[field] == measurement_for_check(correction[field]), "local measurement schema")
            require(other["measurement"] == correction["local_corrected_threshold"] and
                    other["calibration"] == correction["corrected_calibration"] and
                    other["historical_reproduction_status"] == correction["historical_reproduction_status"] and
                    other["numerical_status"] == correction["numerical_status"], "public corrected mixed view")
        else:
            require(other["measurement"] == row["measurement"] and other["calibration"] == row["calibration"], "public PatchCore mixed view")
    warnings = read(directory / "numerical-warnings.json")
    reviews = read(directory / "historical-discrepancies.json")
    for warning in warnings:
        exact_keys(warning, "profile original_model_sha256 tensors")
        require(warning["original_model_sha256"] == h[warning["profile"]]["lineage"]["original_model_sha256"], "public warning lineage")
        for tensor in warning["tensors"]:
            exact_keys(tensor, "tensor nan posinf neginf")
            require(re.fullmatch(r"[A-Za-z0-9_.]+\.running_var", tensor["tensor"]) and
                    type(tensor["posinf"]) is int and tensor["posinf"] > 0 and tensor["nan"] == tensor["neginf"] == 0, "public tensor schema")
    require((sum(len(r["tensors"]) for r in warnings), sum(t["posinf"] for r in warnings for t in r["tensors"])) == (51, 4490), "public warning totals")
    for review in reviews:
        exact_keys(review, "profile numerical_status fields historical_environment local_environment original_threshold corrected_threshold local_original_threshold_tile_counts local_corrected_threshold_tile_counts matching_model_and_split_fingerprints matching_test_population historical_per_example_scores_available cause local_normal_boundary_margins")
        require(review["cause"] == "unresolved" and review["matching_test_population"] is True and
                review["matching_model_and_split_fingerprints"] is True and review["historical_per_example_scores_available"] is False, "public review disposition")
        for field in review["fields"]:
            expected = "field historical reproduced delta tolerance"
            ranked = "local_rank_sensitivity" in field
            exact_keys(field, expected + (" local_rank_sensitivity" if ranked else ""))
            require(field["tolerance"] == (0.0001 if ranked else 0) and abs(field["delta"]) > field["tolerance"], "public review tolerance")
        for side, margin in review["local_normal_boundary_margins"].items():
            require(side in {"nearest_normal_below_or_equal", "nearest_normal_above"} and
                    set(margin) == {"peak_minus_tau"} and numbers(margin, ("peak_minus_tau",)) == margin, "public threshold margin")
    require(len(warnings) == 26 and {r["profile"] for r in warnings} == {key for key, r in c.items() if r["numerical_status"] == FLAGGED}, "public numerical flags")
    require(len(reviews) == 6 and {r["profile"] for r in reviews} == {key for key, r in c.items()
                                                                 if r["historical_reproduction_status"] == "review_required"}, "public review flags")
    require(aggregate(c) == read(directory / "science-summary.json")["correction_effects"], "public summary")
    # Public data and CSVs have no free-form provenance fields or external locations.
    private = re.compile(r'(?i)(?:/(?:home|mnt|Users|tmp)/|[A-Z]:[/\\]|https?://|kaggle-version://|signed[_-]?url|(?:oauth|access)[_-]?token|bundle_location|private-training-archive|hostname|(?:\.jpg|\.jpeg|\.png|\.bmp|\.tif)(?:[" ,]|$))')
    for name in sorted(DATA_FILES):
        require(not private.search((directory / name).read_text(encoding="utf-8")), "private content pattern " + name)
    print("Verified manifest, public measurement schema, coverage, joins, flags, aggregate values and public data content.")


def measurement_for_check(record):
    source = record["metrics"] | {"n_test_good": record["test_tiles"]["normal"],
                                 "n_test_defect": record["test_tiles"]["defective"]}
    for key in ("by_fabric", "rolls", "detection", "image_detection", "pixels_against_ground_truth"):
        if key in record:
            source[key] = record[key]
    return measurement(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--original", type=Path, required=True)
    generate.add_argument("--correction", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--figure", action="store_true")
    for command in ("check", "manifest"):
        sub.add_parser(command).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        build(args.original, args.correction, args.output, args.figure)
    elif args.command == "manifest":
        manifest(args.directory)
    else:
        check(args.directory)
