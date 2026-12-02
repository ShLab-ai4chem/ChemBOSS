#!/usr/bin/env python3
"""Extract single-run order and partition JSON files from consensus run outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_JSON = (
    REPO_ROOT
    / "Data/01-cluster/Suzuki/20260428_openai_api_reaction_category_cluster_consensus_repeat1/consensus_run_outputs.json"
)
DEFAULT_ORDER_REFERENCE = REPO_ROOT / "Data/01-cluster/Suzuki/order_LLM.json"
DEFAULT_PARTITION_REFERENCE = REPO_ROOT / "Data/01-cluster/Suzuki/partition_single_LLM_run1.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Data/01-cluster/Suzuki"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract five standalone single-LLM run order/partition files from consensus_run_outputs.json."
    )
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument("--order-reference", type=Path, default=DEFAULT_ORDER_REFERENCE)
    parser.add_argument("--partition-reference", type=Path, default=DEFAULT_PARTITION_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--file-name-prefix", type=str, default="single_fixed_LLM")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_reference_schemas(order_reference: Any, partition_reference: Any) -> list[str]:
    if not isinstance(order_reference, list) or not all(isinstance(item, str) for item in order_reference):
        raise TypeError("order_LLM.json reference schema must be a plain list of strings.")
    if not isinstance(partition_reference, dict):
        raise TypeError("partition_single_LLM_run1.json reference schema must be a dimension-to-clusters object.")
    dimensions = list(partition_reference.keys())
    if not dimensions:
        raise ValueError("Partition reference contains no dimensions.")
    for dimension, clusters in partition_reference.items():
        if not isinstance(dimension, str):
            raise TypeError("Partition reference dimension keys must be strings.")
        if not isinstance(clusters, list) or not all(isinstance(cluster, list) for cluster in clusters):
            raise TypeError(f"Partition reference for {dimension!r} must be list[list[str]].")
    return dimensions


def extract_runs(payload: Any, dimensions: list[str]) -> tuple[list[list[str]], list[dict[str, list[list[str]]]]]:
    if not isinstance(payload, dict):
        raise TypeError("Input consensus_run_outputs.json must be a JSON object.")
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise TypeError('Input consensus_run_outputs.json must contain a list field "runs".')
    # if len(runs) != 5:
    #     raise ValueError(f"Expected exactly 5 runs, found {len(runs)}.")

    order_outputs: list[list[str]] = []
    partition_outputs: list[dict[str, list[list[str]]]] = []

    for run_index, run in enumerate(runs, start=1):
        run_label = f"run{run_index}"
        if not isinstance(run, dict):
            raise TypeError(f"{run_label} must be a JSON object.")

        order = run.get("order")
        if not isinstance(order, dict):
            raise ValueError(f'{run_label} is missing required object field "order".')
        ordered_dimensions = order.get("ordered_dimensions")
        if not isinstance(ordered_dimensions, list) or not all(isinstance(item, str) for item in ordered_dimensions):
            raise TypeError(f"{run_label}.order.ordered_dimensions must be a list of strings.")
        order_outputs.append(list(ordered_dimensions))

        partitions = run.get("partitions")
        if not isinstance(partitions, dict):
            raise ValueError(f'{run_label} is missing required object field "partitions".')

        run_partition: dict[str, list[list[str]]] = {}
        for dimension in dimensions:
            if dimension not in partitions:
                raise ValueError(f"{run_label}.partitions is missing required dimension {dimension!r}.")
            dimension_payload = partitions[dimension]
            if not isinstance(dimension_payload, dict):
                raise TypeError(f"{run_label}.partitions[{dimension!r}] must be a JSON object.")
            clusters_for_json = dimension_payload.get("clusters_for_json")
            if not isinstance(clusters_for_json, list):
                raise ValueError(f"{run_label}.partitions[{dimension!r}] is missing list field clusters_for_json.")

            clean_clusters: list[list[str]] = []
            for cluster_index, cluster in enumerate(clusters_for_json, start=1):
                if not isinstance(cluster, list):
                    raise TypeError(f"{run_label}.{dimension}.clusters_for_json[{cluster_index}] must be a list.")
                if not all(isinstance(member, str) for member in cluster):
                    raise TypeError(f"{run_label}.{dimension}.clusters_for_json[{cluster_index}] must contain only strings.")
                clean_clusters.append(list(cluster))
            run_partition[dimension] = clean_clusters
        partition_outputs.append(run_partition)

    return order_outputs, partition_outputs


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    payload = load_json(args.input_json)
    order_reference = load_json(args.order_reference)
    partition_reference = load_json(args.partition_reference)
    dimensions = validate_reference_schemas(order_reference, partition_reference)
    order_outputs, partition_outputs = extract_runs(payload, dimensions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for run_index, order_payload in enumerate(order_outputs, start=1):
        write_json(args.output_dir / f"order_{args.file_name_prefix}_run{run_index}.json", order_payload)
    for run_index, partition_payload in enumerate(partition_outputs, start=1):
        write_json(args.output_dir / f"partition_{args.file_name_prefix}_run{run_index}.json", partition_payload)

    print(f"Extracted {len(order_outputs)} order files and {len(partition_outputs)} partition files to {args.output_dir}")


if __name__ == "__main__":
    main()
