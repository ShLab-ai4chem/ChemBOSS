from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


ROOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROOT_DIR.parent
DEFAULT_DATA_DIR = REPO_ROOT / "Data" / "00-basic" / "Suzuki"
DEFAULT_OPTIONS_PATH = DEFAULT_DATA_DIR / "categorical_variable_with_iupac.json"
DEFAULT_SEARCHSPACE_SMILES_PATH = DEFAULT_DATA_DIR / "searchspace_smiles.csv"
DEFAULT_SEARCHSPACE_NAME_PATH = DEFAULT_DATA_DIR / "searchspace_name.csv"
DEFAULT_REFERENCE_PARTITION_PATH = REPO_ROOT / "Data" / "01-cluster" / "Suzuki" / "partition_expert.json"

DEFAULT_OUTPUT_DIR = REPO_ROOT / "Data" / "01-cluster" / "Suzuki"
DEFAULT_RANDOM_OUTPUT_TEMPLATE = "partition_random_run{run:03d}.json"
DEFAULT_RDKIT_OUTPUT_PATH = Path("partition_rdkit_fingerprint.json")
DEFAULT_SUMMARY_OUTPUT_PATH = Path("baseline_partition_summary.md")

DEFAULT_RANDOM_RUNS = 1
DEFAULT_RANDOM_SEED_BASE = 20260325
DEFAULT_RANDOM_SEED_MAX = 500
DEFAULT_N_CLUSTERS = 3
DEFAULT_MIN_CLUSTERS = 2
DEFAULT_MAX_CLUSTERS = 5
DEFAULT_MORGAN_RADIUS = 2
DEFAULT_MORGAN_NBITS = 2048
DEFAULT_INVALID_DISTANCE = 1.0
PLACEHOLDER_VALUES = {"nothing", "none", "null", "na", "n/a", ""}


@dataclass(frozen=True)
class CliConfig:
    """Runtime configuration parsed from CLI arguments."""

    options_json: Path
    searchspace_smiles_csv: Path
    searchspace_name_csv: Path
    reference_partition_json: Path
    output_dir: Path
    summary_output: Path
    random_output_template: str
    rdkit_output: Path
    baseline_method: str
    cluster_count_mode: str
    n_clusters: int
    min_clusters: int
    max_clusters: int
    random_runs: int
    random_seed_base: int
    random_seed_max: int
    morgan_radius: int
    morgan_nbits: int
    invalid_distance: float
    linkage: str


@dataclass
class MappingRecord:
    """Candidate name and structure mapping for one option entry."""

    authoritative_name: str
    common_name: str
    raw_smiles: str | None
    canonical_smiles: str | None
    status: str
    mapping_status: str
    rdkit_valid: bool


@dataclass
class ClusterSelection:
    """Selected cluster count and scoring details for one dimension."""

    selected_k: int
    mode: str
    criterion: str
    score: float | None = None
    fallback_reason: str | None = None
    candidate_scores: dict[int, float] | None = None


@dataclass
class RandomRunResult:
    """One generated random baseline partition."""

    run_index: int
    seed: int
    output_path: Path
    partition: dict[str, list[list[str]]]


def configure_logging() -> None:
    """Configure concise console logging."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args() -> CliConfig:
    """Parse command-line arguments for reusable baseline partition generation."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate random and/or RDKit fingerprint baseline partitions for "
            "options_with_iupac/searchspace_name/searchspace_smiles style datasets."
        )
    )
    parser.add_argument("--options-json", type=Path, default=DEFAULT_OPTIONS_PATH)
    parser.add_argument("--searchspace-smiles-csv", type=Path, default=DEFAULT_SEARCHSPACE_SMILES_PATH)
    parser.add_argument("--searchspace-name-csv", type=Path, default=DEFAULT_SEARCHSPACE_NAME_PATH)
    parser.add_argument("--reference-partition-json", type=Path, default=DEFAULT_REFERENCE_PARTITION_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT_PATH)
    parser.add_argument("--random-output-template", default=DEFAULT_RANDOM_OUTPUT_TEMPLATE)
    parser.add_argument("--rdkit-output", type=Path, default=DEFAULT_RDKIT_OUTPUT_PATH)
    parser.add_argument(
        "--baseline-method",
        choices=("random", "rdkit-fingerprint", "both"),
        default="both",
        help="Which baseline output(s) to generate.",
    )
    parser.add_argument(
        "--cluster-count-mode",
        choices=("fixed", "auto"),
        default="fixed",
        help="Use --n-clusters exactly, or select k per dimension automatically.",
    )
    parser.add_argument("--n-clusters", type=positive_int, default=DEFAULT_N_CLUSTERS)
    parser.add_argument("--min-clusters", type=positive_int, default=DEFAULT_MIN_CLUSTERS)
    parser.add_argument(
        "--max-clusters",
        type=positive_int,
        default=DEFAULT_MAX_CLUSTERS,
        help="Upper bound for auto k selection. Default is conservatively capped at 5.",
    )
    parser.add_argument("--random-runs", type=positive_int, default=DEFAULT_RANDOM_RUNS)
    parser.add_argument("--random-seed-base", type=int, default=DEFAULT_RANDOM_SEED_BASE)
    parser.add_argument("--random-seed-max", type=non_negative_int, default=DEFAULT_RANDOM_SEED_MAX)
    parser.add_argument("--morgan-radius", type=non_negative_int, default=DEFAULT_MORGAN_RADIUS)
    parser.add_argument("--morgan-nbits", type=positive_int, default=DEFAULT_MORGAN_NBITS)
    parser.add_argument("--invalid-distance", type=float, default=DEFAULT_INVALID_DISTANCE)
    parser.add_argument("--linkage", choices=("average", "complete", "single"), default="average")

    args = parser.parse_args()
    config = CliConfig(**vars(args))
    validate_config(config, parser)
    return config


def positive_int(value: str) -> int:
    """argparse type for positive integers."""

    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def non_negative_int(value: str) -> int:
    """argparse type for non-negative integers."""

    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def validate_config(config: CliConfig, parser: argparse.ArgumentParser) -> None:
    """Validate argument combinations that argparse cannot express alone."""

    if config.cluster_count_mode == "auto" and config.min_clusters > config.max_clusters:
        parser.error("--min-clusters must be <= --max-clusters in auto mode")
    if config.invalid_distance < 0:
        parser.error("--invalid-distance must be >= 0")
    if config.baseline_method in {"random", "both"}:
        if config.random_runs > config.random_seed_max + 1:
            parser.error("--random-runs cannot exceed the number of unique seeds in [0, --random-seed-max]")
        if (
            config.random_runs > 1
            and "{run" not in config.random_output_template
            and "{seed" not in config.random_output_template
        ):
            parser.error("--random-output-template must include {run} or {seed} when --random-runs > 1")


def resolve_output_path(path: Path, output_dir: Path) -> Path:
    """Resolve a path, treating relative outputs as relative to output_dir."""

    if path.is_absolute():
        return path
    return output_dir / path


def load_json(path: Path) -> dict:
    """Load a JSON object from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def load_options(path: Path) -> dict[str, list[dict[str, str]]]:
    """Load options_with_iupac.json and validate the top-level schema."""

    options = load_json(path)
    if not isinstance(options, dict):
        raise ValueError(f"Unexpected options schema: {path}")
    return options


def load_reference_key_order(path: Path) -> list[str]:
    """Read dimension order from a reference partition JSON."""

    reference = load_json(path)
    if not isinstance(reference, dict):
        raise ValueError(f"Unexpected reference partition schema: {path}")
    return list(reference.keys())


def load_searchspace_frames(smiles_path: Path, names_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load aligned searchspace_name and searchspace_smiles CSV files."""

    smiles_df = pd.read_csv(smiles_path)
    names_df = pd.read_csv(names_path)
    if list(smiles_df.columns) != list(names_df.columns):
        raise ValueError("searchspace_name.csv and searchspace_smiles.csv columns do not align")
    if len(smiles_df) != len(names_df):
        raise ValueError("searchspace_name.csv and searchspace_smiles.csv row counts do not align")
    return names_df, smiles_df


def canonicalize_smiles(raw_smiles: str | None) -> tuple[str | None, bool]:
    """Return a canonical SMILES string when RDKit can parse the raw value."""

    if raw_smiles is None:
        return None, False
    text = str(raw_smiles).strip()
    if not text or text.lower() in PLACEHOLDER_VALUES:
        return None, False
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, False
    return Chem.MolToSmiles(mol, canonical=True), True


def build_mapping_records(
    options: dict[str, list[dict[str, str]]],
    names_df: pd.DataFrame,
    smiles_df: pd.DataFrame,
) -> tuple[dict[str, list[MappingRecord]], dict[str, list[str]]]:
    """Map authoritative IUPAC option names to aligned raw SMILES values."""

    mapping_records: dict[str, list[MappingRecord]] = {}
    issues: dict[str, list[str]] = defaultdict(list)

    for dimension, entries in options.items():
        if dimension not in names_df.columns:
            raise ValueError(f"Dimension {dimension!r} is missing from searchspace CSV columns")

        name_to_smiles: dict[str, set[str]] = defaultdict(set)
        for row_idx in range(len(names_df)):
            name_value = names_df.iloc[row_idx][dimension]
            smiles_value = smiles_df.iloc[row_idx][dimension]
            if pd.isna(name_value):
                continue
            name_to_smiles[str(name_value)].add("" if pd.isna(smiles_value) else str(smiles_value))

        records: list[MappingRecord] = []
        for entry in entries:
            authoritative_name = entry["iupac_name"]
            common_name = entry["common_name"]
            mapped_smiles = sorted(name_to_smiles.get(authoritative_name, set()))

            if len(mapped_smiles) == 1:
                raw_smiles = mapped_smiles[0]
                mapping_status = "unique"
            elif len(mapped_smiles) == 0:
                raw_smiles = None
                mapping_status = "missing"
                issues[dimension].append(f"{authoritative_name}: 未在 searchspace_name/searchspace_smiles 对齐数据中找到。")
            else:
                raw_smiles = mapped_smiles[0]
                mapping_status = "ambiguous_choose_lexicographically"
                issues[dimension].append(
                    f"{authoritative_name}: 出现多个候选 SMILES，按字典序选择 `{raw_smiles}`，其余为 {mapped_smiles[1:]}。"
                )

            canonical_smiles, rdkit_valid = canonicalize_smiles(raw_smiles)
            records.append(
                MappingRecord(
                    authoritative_name=authoritative_name,
                    common_name=common_name,
                    raw_smiles=raw_smiles,
                    canonical_smiles=canonical_smiles,
                    status=entry.get("status", ""),
                    mapping_status=mapping_status,
                    rdkit_valid=rdkit_valid,
                )
            )

        mapping_records[dimension] = records

    return mapping_records, issues


def ordered_dimensions(key_order: Iterable[str], mapping_records: dict[str, list[MappingRecord]]) -> list[str]:
    """Return stable output order: reference keys first, then any extra option dimensions."""

    ordered = [dimension for dimension in key_order if dimension in mapping_records]
    ordered.extend(dimension for dimension in mapping_records if dimension not in ordered)
    return ordered


def ordered_names(records: list[MappingRecord]) -> list[str]:
    """Return authoritative IUPAC candidate names in input order."""

    return [record.authoritative_name for record in records]


def split_balanced_sizes(n_items: int, n_clusters: int) -> list[int]:
    """Split n_items into n_clusters sizes that differ by at most one."""

    base = n_items // n_clusters
    remainder = n_items % n_clusters
    return [base + (1 if idx < remainder else 0) for idx in range(n_clusters)]


def random_balanced_partition(names: list[str], rng: np.random.Generator, n_clusters: int) -> list[list[str]]:
    """Build a reproducible balanced random partition while preserving intra-cluster order."""

    shuffled_indices = list(rng.permutation(len(names)))
    sizes = split_balanced_sizes(len(names), n_clusters)

    index_to_position = {idx: idx for idx in range(len(names))}
    clusters: list[list[str]] = []
    cursor = 0
    for size in sizes:
        chosen_indices = shuffled_indices[cursor : cursor + size]
        chosen_indices.sort(key=index_to_position.get)
        clusters.append([names[idx] for idx in chosen_indices])
        cursor += size
    return clusters


def make_morgan_generator(radius: int, nbits: int) -> rdFingerprintGenerator.FingerprintGenerator64:
    """Create a Morgan fingerprint generator from CLI settings."""

    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)


def build_rdkit_distance_matrix(
    records: list[MappingRecord],
    morgan_generator: rdFingerprintGenerator.FingerprintGenerator64,
    invalid_distance: float,
) -> tuple[np.ndarray, list[str]]:
    """Build a Tanimoto distance matrix with conservative distances for invalid structures."""

    n_items = len(records)
    distance_matrix = np.full((n_items, n_items), invalid_distance, dtype=float)
    np.fill_diagonal(distance_matrix, 0.0)

    invalid_names: list[str] = []
    fingerprints = {}

    for idx, record in enumerate(records):
        if not record.rdkit_valid or record.canonical_smiles is None:
            invalid_names.append(record.authoritative_name)
            continue
        mol = Chem.MolFromSmiles(record.canonical_smiles)
        if mol is None:
            invalid_names.append(record.authoritative_name)
            continue
        fingerprints[idx] = morgan_generator.GetFingerprint(mol)

    valid_indices = sorted(fingerprints.keys())
    for i, idx_i in enumerate(valid_indices):
        for idx_j in valid_indices[i:]:
            similarity = DataStructs.TanimotoSimilarity(fingerprints[idx_i], fingerprints[idx_j])
            distance = 1.0 - float(similarity)
            distance_matrix[idx_i, idx_j] = distance
            distance_matrix[idx_j, idx_i] = distance

    return distance_matrix, invalid_names


def make_agglomerative(n_clusters: int, linkage: str) -> AgglomerativeClustering:
    """Create an agglomerative model with compatibility for older sklearn versions."""

    try:
        return AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage=linkage,
        )
    except TypeError:
        return AgglomerativeClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            linkage=linkage,
        )


def fit_agglomerative_labels(distance_matrix: np.ndarray, n_clusters: int, linkage: str) -> np.ndarray:
    """Fit agglomerative clustering on a precomputed distance matrix."""

    model = make_agglomerative(n_clusters=n_clusters, linkage=linkage)
    return model.fit_predict(distance_matrix)


def labels_to_ordered_clusters(labels: np.ndarray, names: list[str], n_clusters: int) -> list[list[str]]:
    """Convert sklearn labels into stable, reference-order cluster lists."""

    grouped: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for idx, (label, name) in enumerate(zip(labels, names)):
        grouped[int(label)].append((idx, name))

    ordered_label_groups = sorted(grouped.values(), key=lambda group: min(idx for idx, _ in group))
    clusters = [[name for _, name in sorted(group)] for group in ordered_label_groups]
    while len(clusters) < n_clusters:
        clusters.append([])
    return clusters


def sequential_partition(records: list[MappingRecord], n_clusters: int) -> list[list[str]]:
    """Fallback partition used when agglomerative clustering is not valid."""

    names = ordered_names(records)
    sizes = split_balanced_sizes(len(names), n_clusters)
    clusters: list[list[str]] = []
    cursor = 0
    for size in sizes:
        clusters.append(names[cursor : cursor + size])
        cursor += size
    return clusters


def rdkit_agglomerative_partition(
    records: list[MappingRecord],
    n_clusters: int,
    distance_matrix: np.ndarray,
    invalid_names: list[str],
    linkage: str,
) -> tuple[list[list[str]], list[str]]:
    """Cluster candidates using RDKit Morgan fingerprints and agglomerative clustering."""

    names = ordered_names(records)
    if n_clusters <= 1:
        return [names], invalid_names
    if len(names) < n_clusters:
        return sequential_partition(records, n_clusters), invalid_names

    labels = fit_agglomerative_labels(distance_matrix, n_clusters=n_clusters, linkage=linkage)
    return labels_to_ordered_clusters(labels, names, n_clusters), invalid_names


def select_cluster_count_auto(
    records: list[MappingRecord],
    distance_matrix: np.ndarray,
    min_clusters: int,
    max_clusters: int,
    linkage: str,
    dimension: str,
) -> ClusterSelection:
    """Select k by maximizing silhouette score on a precomputed distance matrix."""

    n_items = len(records)
    if n_items <= 1:
        reason = "候选数量不足以计算 silhouette，回退为 1 个簇。"
        logging.info("Auto k fallback for %s: %s", dimension, reason)
        return ClusterSelection(selected_k=1, mode="auto", criterion="silhouette_precomputed", fallback_reason=reason)

    upper = min(max_clusters, n_items)
    lower = min(min_clusters, upper)
    candidate_scores: dict[int, float] = {}
    best_k: int | None = None
    best_score: float | None = None
    fallback_reasons: list[str] = []

    for k in range(lower, upper + 1):
        if k <= 1:
            fallback_reasons.append(f"k={k}: silhouette 至少需要 2 个簇")
            continue
        try:
            labels = fit_agglomerative_labels(distance_matrix, n_clusters=k, linkage=linkage)
            unique_labels = set(int(label) for label in labels)
            if len(unique_labels) <= 1 or len(unique_labels) >= n_items:
                fallback_reasons.append(f"k={k}: silhouette 要求标签数量在 2 到 n_items-1 之间")
                continue
            score = float(silhouette_score(distance_matrix, labels, metric="precomputed"))
        except Exception as exc:  # noqa: BLE001 - sklearn/RDKit edge cases should fall back cleanly.
            fallback_reasons.append(f"k={k}: silhouette 计算失败：{exc}")
            continue

        candidate_scores[k] = score
        if best_score is None or score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and k < best_k):
            best_k = k
            best_score = score

    if best_k is not None:
        return ClusterSelection(
            selected_k=best_k,
            mode="auto",
            criterion="silhouette_precomputed",
            score=best_score,
            candidate_scores=candidate_scores,
        )

    fallback_k = lower if lower >= 1 else 1
    reason = "；".join(fallback_reasons) if fallback_reasons else "没有可用的 silhouette 候选 k"
    logging.info("Auto k fallback for %s: selected k=%d because %s", dimension, fallback_k, reason)
    return ClusterSelection(
        selected_k=fallback_k,
        mode="auto",
        criterion="silhouette_precomputed",
        fallback_reason=reason,
        candidate_scores=candidate_scores,
    )


def select_cluster_counts(
    config: CliConfig,
    ordered_dimension_names: list[str],
    mapping_records: dict[str, list[MappingRecord]],
    distance_cache: dict[str, tuple[np.ndarray, list[str]]],
) -> dict[str, ClusterSelection]:
    """Determine the cluster count to use for each dimension."""

    selections: dict[str, ClusterSelection] = {}
    if config.cluster_count_mode == "fixed":
        for dimension in ordered_dimension_names:
            selections[dimension] = ClusterSelection(
                selected_k=config.n_clusters,
                mode="fixed",
                criterion="user_fixed_n_clusters",
            )
        return selections

    for dimension in ordered_dimension_names:
        distance_matrix, _ = distance_cache[dimension]
        selections[dimension] = select_cluster_count_auto(
            records=mapping_records[dimension],
            distance_matrix=distance_matrix,
            min_clusters=config.min_clusters,
            max_clusters=config.max_clusters,
            linkage=config.linkage,
            dimension=dimension,
        )
    return selections


def sample_random_seeds(random_runs: int, random_seed_base: int, random_seed_max: int) -> list[int]:
    """Sample unique random run seeds reproducibly from [0, random_seed_max]."""

    rng = np.random.default_rng(random_seed_base)
    seeds = rng.choice(random_seed_max + 1, size=random_runs, replace=False)
    return [int(seed) for seed in seeds]


def format_random_output_path(template: str, output_dir: Path, run_index: int, seed: int) -> Path:
    """Format the random output template using run and seed placeholders."""

    try:
        rendered = template.format(run=run_index, seed=seed)
    except KeyError as exc:
        raise ValueError(f"Unsupported placeholder in --random-output-template: {exc}") from exc
    return resolve_output_path(Path(rendered), output_dir)


def build_random_partition(
    ordered_dimension_names: list[str],
    expected_names: dict[str, list[str]],
    cluster_selections: dict[str, ClusterSelection],
    seed: int,
) -> dict[str, list[list[str]]]:
    """Generate one random balanced partition across all dimensions."""

    rng = np.random.default_rng(seed)
    partition: dict[str, list[list[str]]] = {}
    for dimension in ordered_dimension_names:
        partition[dimension] = random_balanced_partition(
            expected_names[dimension],
            rng=rng,
            n_clusters=cluster_selections[dimension].selected_k,
        )
    return partition


def build_rdkit_partition(
    ordered_dimension_names: list[str],
    mapping_records: dict[str, list[MappingRecord]],
    cluster_selections: dict[str, ClusterSelection],
    distance_cache: dict[str, tuple[np.ndarray, list[str]]],
    linkage: str,
) -> tuple[dict[str, list[list[str]]], dict[str, list[str]]]:
    """Generate the RDKit fingerprint baseline across all dimensions."""

    partition: dict[str, list[list[str]]] = {}
    invalid_by_dimension: dict[str, list[str]] = {}
    for dimension in ordered_dimension_names:
        distance_matrix, invalid_names = distance_cache[dimension]
        clusters, invalid_names = rdkit_agglomerative_partition(
            records=mapping_records[dimension],
            n_clusters=cluster_selections[dimension].selected_k,
            distance_matrix=distance_matrix,
            invalid_names=invalid_names,
            linkage=linkage,
        )
        partition[dimension] = clusters
        invalid_by_dimension[dimension] = invalid_names
    return partition, invalid_by_dimension


def build_distance_cache(
    ordered_dimension_names: list[str],
    mapping_records: dict[str, list[MappingRecord]],
    config: CliConfig,
) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Build RDKit distance matrices needed for RDKit output or auto k selection."""

    morgan_generator = make_morgan_generator(config.morgan_radius, config.morgan_nbits)
    cache: dict[str, tuple[np.ndarray, list[str]]] = {}
    for dimension in ordered_dimension_names:
        cache[dimension] = build_rdkit_distance_matrix(
            mapping_records[dimension],
            morgan_generator=morgan_generator,
            invalid_distance=config.invalid_distance,
        )
    return cache


def validate_partition(
    partition: dict[str, list[list[str]]],
    expected_names: dict[str, list[str]],
    expected_cluster_counts: dict[str, int],
    label: str,
) -> None:
    """Validate output dimensions, cluster counts, membership, and duplicates."""

    for dimension, names in expected_names.items():
        clusters = partition.get(dimension)
        if clusters is None:
            raise ValueError(f"{label}: missing dimension {dimension}")
        expected_cluster_count = expected_cluster_counts[dimension]
        if len(clusters) != expected_cluster_count:
            raise ValueError(
                f"{label}: dimension {dimension} has {len(clusters)} clusters, expected {expected_cluster_count}"
            )
        flattened = [item for cluster in clusters for item in cluster]
        if len(flattened) != len(names):
            raise ValueError(f"{label}: dimension {dimension} candidate count mismatch")
        if sorted(flattened) != sorted(names):
            raise ValueError(f"{label}: dimension {dimension} candidates differ from expected set")
        if len(flattened) != len(set(flattened)):
            raise ValueError(f"{label}: dimension {dimension} contains duplicate candidates")


def order_partition(partition: dict[str, list[list[str]]], key_order: Iterable[str]) -> dict[str, list[list[str]]]:
    """Order partition dimensions by a reference key order."""

    ordered: dict[str, list[list[str]]] = {}
    for key in key_order:
        if key in partition:
            ordered[key] = partition[key]
    for key in partition:
        if key not in ordered:
            ordered[key] = partition[key]
    return ordered


def write_json(path: Path, payload: dict[str, list[list[str]]]) -> None:
    """Write a partition JSON with UTF-8 and stable indentation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def join_items(items: list[str]) -> str:
    """Join Chinese list items for markdown tables."""

    return "、".join(items) if items else "无"


def format_path(path: Path) -> str:
    """Format a path for markdown."""

    return str(path)


def cluster_sizes(partition: dict[str, list[list[str]]], dimension: str) -> str:
    """Return slash-separated cluster sizes for one dimension."""

    return "/".join(str(len(cluster)) for cluster in partition[dimension])


def describe_selection(selection: ClusterSelection) -> str:
    """Describe fixed/auto k selection in Chinese."""

    if selection.mode == "fixed":
        return f"固定 k={selection.selected_k}"
    if selection.score is not None:
        return f"k={selection.selected_k}，silhouette={selection.score:.4f}"
    return f"k={selection.selected_k}，fallback：{selection.fallback_reason}"


def build_summary(
    config: CliConfig,
    mapping_records: dict[str, list[MappingRecord]],
    mapping_issues: dict[str, list[str]],
    ordered_dimension_names: list[str],
    cluster_selections: dict[str, ClusterSelection],
    random_results: list[RandomRunResult],
    rdkit_partition: dict[str, list[list[str]]] | None,
    rdkit_invalid: dict[str, list[str]],
    random_output_paths: list[Path],
    rdkit_output_path: Path | None,
    summary_output_path: Path,
) -> str:
    """Build a Chinese markdown report for the generated baseline partitions."""

    lines = [
        "# 基线聚类划分说明",
        "",
        "## 1. 任务说明",
        "- 本脚本作为可复用 CLI 工具生成对照聚类基线，可选择随机平衡划分、RDKit 指纹相似度聚类，或两者都生成。",
        "- 输出 JSON 的层级对齐参考 partition：顶层为维度，值为 cluster 列表，cluster 内为候选名称列表。",
        "- 输出候选名称统一使用 `options_with_iupac.json` 中的 `iupac_name` 作为权威名称，并保留稳定输出顺序。",
        "",
        "## 2. 输入文件与解析方式",
        f"- 主输入 1：`{format_path(config.options_json)}`，用于读取各维度候选的 `common_name`、`iupac_name`、原始状态信息。",
        f"- 主输入 2：`{format_path(config.searchspace_smiles_csv)}`，用于读取搜索空间中每个实验组合的原始取值编码。",
        f"- 辅助对齐文件：`{format_path(config.searchspace_name_csv)}`，其列和行与 `searchspace_smiles.csv` 对齐，用于把名称列与 SMILES 列逐行对应起来。",
        f"- 参考 partition：`{format_path(config.reference_partition_json)}`，用于确定输出维度顺序。",
        "- 名称到 SMILES 的规则是：先用 `searchspace_name.csv` 中同维度名称匹配，再用与其同一行的 `searchspace_smiles.csv` 取值作为原始 SMILES/编码。",
        "",
        "## 3. 输出文件",
        f"- 输出目录：`{format_path(config.output_dir)}`",
        f"- summary：`{format_path(summary_output_path)}`",
    ]

    if random_output_paths:
        lines.append("- 随机基线输出：")
        for path in random_output_paths:
            lines.append(f"  - `{format_path(path)}`")
    else:
        lines.append("- 随机基线输出：本次未生成")

    if rdkit_output_path is not None:
        lines.append(f"- RDKit 指纹基线输出：`{format_path(rdkit_output_path)}`")
    else:
        lines.append("- RDKit 指纹基线输出：本次未生成")

    lines.extend(
        [
            "",
            "## 4. 基线方法与簇数量",
            f"- 请求的 baseline method：`{config.baseline_method}`",
            f"- 簇数量模式：`{config.cluster_count_mode}`",
        ]
    )
    if config.cluster_count_mode == "fixed":
        lines.append(f"- 固定簇数量：`{config.n_clusters}`")
    else:
        lines.extend(
            [
                f"- 自动选择范围：`{config.min_clusters}` 到 `min({config.max_clusters}, n_items)`；默认上限为 5，避免无监督小样本场景中过度切分。",
                "- 选择准则：优先使用预计算距离矩阵上的 silhouette score；若某个 k 不满足 silhouette 条件或计算失败，则跳过该 k。",
                "- 如果所有候选 k 都不可用，则保守回退到自动范围下界，并在下表记录 fallback 原因。",
                "",
                "| 维度 | 候选数量 | 选择结果 | 候选 k 分数 |",
                "|---|---:|---|---|",
            ]
        )
        for dimension in ordered_dimension_names:
            selection = cluster_selections[dimension]
            score_text = "、".join(
                f"k={k}: {score:.4f}" for k, score in sorted((selection.candidate_scores or {}).items())
            )
            lines.append(
                f"| {dimension} | {len(mapping_records[dimension])} | {describe_selection(selection)} | {score_text or '无'} |"
            )

    lines.extend(
        [
            "",
            "## 5. 随机平衡划分方法",
        ]
    )
    if random_results:
        lines.extend(
            [
                f"- 随机运行次数：`{config.random_runs}`",
                f"- 随机种子生成方式：使用 `random_seed_base={config.random_seed_base}` 初始化确定性 RNG，"
                f"从 `[0, {config.random_seed_max}]` 中无放回抽取每次运行的 seed。",
                f"- 本次随机 seeds：`{', '.join(str(result.seed) for result in random_results)}`",
                "- 每次运行中，先对候选索引做随机打乱，再按选定簇数量尽可能均衡切分。",
                "- 为尽量保留原始候选顺序，进入某个簇后的候选会按 `options_with_iupac.json` 中的原始顺序输出。",
            ]
        )
    else:
        lines.append("- 本次未请求随机基线。")

    lines.extend(
        [
            "",
            "## 6. RDKit 指纹聚类方法",
        ]
    )
    if rdkit_partition is not None or config.cluster_count_mode == "auto":
        lines.extend(
            [
                f"- 使用 RDKit Morgan 指纹，参数为：`radius = {config.morgan_radius}`，`nBits = {config.morgan_nbits}`。",
                "- 对每个候选的原始取值先做保守 canonicalization：`MolFromSmiles` 成功后使用 `MolToSmiles(..., canonical=True)`。",
                "- 分子相似度使用 Tanimoto similarity，距离矩阵定义为 `D_ij = 1 - S_ij`。",
                f"- 聚类器使用 `sklearn.cluster.AgglomerativeClustering`，配置为：`metric='precomputed'`、`linkage='{config.linkage}'`。",
                f"- 对 `Nothing` 或其它无法被 RDKit 解析的取值，不伪造指纹；其 fallback 距离规则为：与其它任意不同候选的距离设为 `{config.invalid_distance}`，与自身距离为 `0`。",
                "- 聚类标签输出时按各簇中最早出现的原始候选顺序重新排序，以保证结果稳定。",
            ]
        )
    else:
        lines.append("- 本次未请求 RDKit 指纹基线，且固定簇数量模式不需要计算 RDKit 距离矩阵。")

    lines.extend(["", "## 7. 输出结果概览"])
    header = ["维度", "候选数量", "选定簇数"]
    for result in random_results:
        header.append(f"random run{result.run_index:03d} 簇大小")
    if rdkit_partition is not None:
        header.append("RDKit 簇大小")
    header.append("无有效 SMILES 候选")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---" if idx == 0 else "---:" for idx in range(len(header))) + "|")

    for dimension in ordered_dimension_names:
        row = [
            dimension,
            str(len(mapping_records[dimension])),
            str(cluster_selections[dimension].selected_k),
        ]
        for result in random_results:
            row.append(cluster_sizes(result.partition, dimension))
        if rdkit_partition is not None:
            row.append(cluster_sizes(rdkit_partition, dimension))
        row.append(join_items(rdkit_invalid.get(dimension, [])) if rdkit_invalid else "未计算")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(
        [
            "",
            "## 8. 注意事项",
            "- 这些基线只提供对照，不代表化学上最优或最合理的功能分群。",
            "- 随机基线只保证簇大小尽量均衡，不包含任何化学信息。",
            "- RDKit 基线只依赖当前搜索空间文件中可解析的原始取值；不会为 `Nothing` 或无效条目伪造 SMILES 或指纹。",
            "- 对盐、离子对、金属配合物等条目，Morgan 指纹是基于当前 RDKit 可解析结构直接生成，未做去盐、去金属或反应中心特化处理。",
            "- 名称与 SMILES 的映射依赖 `searchspace_name.csv` 与 `searchspace_smiles.csv` 的行对齐关系；如果上游文件未来改版，需要重新核对该假设。",
        ]
    )

    any_issues = any(mapping_issues.values())
    any_invalid = any(rdkit_invalid.values())
    if any_issues or any_invalid:
        lines.extend(["", "## 9. 映射异常与 fallback 记录"])
        if any_issues:
            for dimension, issue_list in mapping_issues.items():
                if not issue_list:
                    continue
                lines.append(f"- `{dimension}` 映射异常：")
                for issue in issue_list:
                    lines.append(f"  - {issue}")
        if any_invalid:
            for dimension, invalid_names in rdkit_invalid.items():
                if invalid_names:
                    lines.append(f"- `{dimension}` 无法生成 RDKit 指纹：{join_items(invalid_names)}")

    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point."""

    configure_logging()
    config = parse_args()

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_output_path = resolve_output_path(config.summary_output, output_dir)
    rdkit_output_path = resolve_output_path(config.rdkit_output, output_dir)

    logging.info("Loading options and search space files")
    options = load_options(config.options_json)
    key_order = load_reference_key_order(config.reference_partition_json)
    names_df, smiles_df = load_searchspace_frames(config.searchspace_smiles_csv, config.searchspace_name_csv)
    mapping_records, mapping_issues = build_mapping_records(options, names_df, smiles_df)

    ordered_dimension_names = ordered_dimensions(key_order, mapping_records)
    expected_names = {dimension: ordered_names(mapping_records[dimension]) for dimension in ordered_dimension_names}

    needs_rdkit_distances = config.baseline_method in {"rdkit-fingerprint", "both"} or config.cluster_count_mode == "auto"
    distance_cache: dict[str, tuple[np.ndarray, list[str]]] = {}
    if needs_rdkit_distances:
        logging.info("Building RDKit distance matrices")
        distance_cache = build_distance_cache(ordered_dimension_names, mapping_records, config)

    cluster_selections = select_cluster_counts(config, ordered_dimension_names, mapping_records, distance_cache)
    expected_cluster_counts = {
        dimension: selection.selected_k for dimension, selection in cluster_selections.items()
    }

    random_results: list[RandomRunResult] = []
    random_output_paths: list[Path] = []
    if config.baseline_method in {"random", "both"}:
        seeds = sample_random_seeds(config.random_runs, config.random_seed_base, config.random_seed_max)
        for run_index, seed in enumerate(seeds, start=1):
            logging.info("Building random partition run %03d with seed %d", run_index, seed)
            random_partition = build_random_partition(
                ordered_dimension_names=ordered_dimension_names,
                expected_names=expected_names,
                cluster_selections=cluster_selections,
                seed=seed,
            )
            random_partition = order_partition(random_partition, ordered_dimension_names)
            validate_partition(random_partition, expected_names, expected_cluster_counts, f"partition_random_run{run_index:03d}")
            output_path = format_random_output_path(config.random_output_template, output_dir, run_index, seed)
            write_json(output_path, random_partition)
            random_output_paths.append(output_path)
            random_results.append(
                RandomRunResult(
                    run_index=run_index,
                    seed=seed,
                    output_path=output_path,
                    partition=random_partition,
                )
            )
            logging.info("Wrote %s", output_path)

    rdkit_partition: dict[str, list[list[str]]] | None = None
    rdkit_invalid: dict[str, list[str]] = {}
    actual_rdkit_output_path: Path | None = None
    if config.baseline_method in {"rdkit-fingerprint", "both"}:
        logging.info("Building RDKit fingerprint partition")
        rdkit_partition, rdkit_invalid = build_rdkit_partition(
            ordered_dimension_names=ordered_dimension_names,
            mapping_records=mapping_records,
            cluster_selections=cluster_selections,
            distance_cache=distance_cache,
            linkage=config.linkage,
        )
        rdkit_partition = order_partition(rdkit_partition, ordered_dimension_names)
        validate_partition(rdkit_partition, expected_names, expected_cluster_counts, "partition_rdkit_fingerprint")
        write_json(rdkit_output_path, rdkit_partition)
        actual_rdkit_output_path = rdkit_output_path
        logging.info("Wrote %s", rdkit_output_path)
    elif distance_cache:
        rdkit_invalid = {dimension: invalid_names for dimension, (_, invalid_names) in distance_cache.items()}

    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.write_text(
        build_summary(
            config=config,
            mapping_records=mapping_records,
            mapping_issues=mapping_issues,
            ordered_dimension_names=ordered_dimension_names,
            cluster_selections=cluster_selections,
            random_results=random_results,
            rdkit_partition=rdkit_partition,
            rdkit_invalid=rdkit_invalid,
            random_output_paths=random_output_paths,
            rdkit_output_path=actual_rdkit_output_path,
            summary_output_path=summary_output_path,
        ),
        encoding="utf-8",
    )
    logging.info("Wrote %s", summary_output_path)


if __name__ == "__main__":
    main()
