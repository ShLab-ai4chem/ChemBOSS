from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from core.settings import get_settings
from sklearn.cluster import AgglomerativeClustering

try:
    from loguru import logger
except ImportError:  # pragma: no cover - environment fallback
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    class _StdLogger:
        def info(self, message: str, *args: Any) -> None:
            logging.info(message.format(*args))

        def warning(self, message: str, *args: Any) -> None:
            logging.warning(message.format(*args))

        def error(self, message: str, *args: Any) -> None:
            logging.error(message.format(*args))

    logger = _StdLogger()

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - environment fallback
    OpenAI = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_JSON = REPO_ROOT / "Data/00-basic/Suzuki/categorical_variable_with_iupac.json"
DEFAULT_REACTION_CONTEXT_JSON = REPO_ROOT / "Data/00-basic/Suzuki/reaction_category_with_iupac.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Data/01-cluster/Suzuki/20260427_openai_api_reaction_category_cluster_consensus"

ORDER_CONSENSUS_JSON = "order_consensus.json"
PARTITION_CONSENSUS_JSON = "partition_consensus.json"
CONSENSUS_MATRIX_CSV = "consensus_matrix_values.csv"
CONSENSUS_RUN_OUTPUTS_JSON = "consensus_run_outputs.json"
CONSENSUS_SUMMARY_MD = "consensus_summary.md"
CONSENSUS_HEATMAP_PNG = "consensus_matrix_heatmap.png"
ORDER_PAIRWISE_VOTES_CSV = "consensus_order_pairwise_votes.csv"
PARTITION_SUMMARY_CSV = "consensus_partition_summary.csv"

SYSTEM_PROMPT = """
You are a careful chemistry research assistant for reaction-space design.
Your task is to reason about reaction variable importance and clustering using only:
1. the provided candidate-variable JSON-derived context,
2. your own scientific reasoning,
3. optional web search if available.

Hard constraints:
- Treat low-confidence entries cautiously rather than deleting them.
- If an entry is named "Nothing", treat it as a meaningful absence condition
  (for example no ligand / no additive / no extra component), not as a normal molecule.
- When asked to return JSON, return valid JSON only.
""".strip()


PROMPT_VARIANTS = [
    "Cluster candidates based on the most influential physicochemical properties for this reaction dimension.",
    "First identify reaction-relevant differentiating features, then group candidates with similar expected behavior.",
    "Emphasize catalyst activation/deactivation, solubility, electronic effect, steric effect, basicity/nucleophilicity, leaving-group ability, and reaction medium effects where relevant.",
    "Prefer conservative clusters that avoid over-fragmentation while preserving chemically meaningful distinctions.",
    "Prefer chemically interpretable clusters; if a candidate is named Nothing, allow it to remain a special absence-condition cluster if appropriate.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consensus-based LLM reaction-variable clustering with co-association matrices."
    )
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument("--reaction-context-json", type=Path, default=DEFAULT_REACTION_CONTEXT_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=str, default="gpt-5.4-thinking")
    parser.add_argument("--model-list", type=str, default=None)
    parser.add_argument("--n-runs", type=int, default=5)
    parser.add_argument("--temperature-list", type=str, default="0.1, 0.2, 0.3, 0.4, 0.5")
    parser.add_argument("--prompt-variant-mode", choices=("fixed", "cycle"), default="cycle")
    parser.add_argument(
        "--candidate-order-mode",
        choices=("fixed", "shuffle", "reverse", "cycle"),
        default="shuffle",
    )
    parser.add_argument("--consensus-linkage", choices=("average", "complete", "single"), default="average")
    parser.add_argument("--target-clusters", type=str, default="auto")
    parser.add_argument("--max-clusters-per-dimension", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-web-search", action="store_true")
    parser.add_argument("--random-seed", type=int, default=20260427)
    parser.add_argument(
        "--heatmap-only-from-run-outputs",
        type=Path,
        default=None,
        help="Regenerate consensus heatmap PNG files from an existing consensus_run_outputs.json without API calls.",
    )
    return parser.parse_args()


def build_client() -> Tuple[Optional[OpenAI], Any]:
    settings = get_settings()
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url) if OpenAI is not None else None
    return client, settings


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def json_dump(payload: Any) -> str: # 把任意数据结构转换成.json
    return json.dumps(payload, ensure_ascii=False, indent=2)


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_input_json(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Input JSON does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Input JSON must be a non-empty object keyed by reaction variable dimensions.")

    normalized: Dict[str, List[Dict[str, Any]]] = {}
    for dimension, entries in payload.items():
        dimension_name = clean_text(dimension)
        if not dimension_name or not isinstance(entries, list) or not entries:
            continue
        valid_entries: List[Dict[str, Any]] = []
        seen_names = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            common_name = clean_text(entry.get("common_name"))
            if not common_name or common_name in seen_names:
                continue
            seen_names.add(common_name)
            valid_entries.append(dict(entry))
        if valid_entries:
            normalized[dimension_name] = valid_entries

    if not normalized:
        raise ValueError("Input JSON contains no valid dimension entries.")
    return normalized


def load_reaction_context_json(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Reaction context JSON does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Reaction context JSON must be a non-empty object keyed by reaction dimensions.")

    normalized: Dict[str, List[Dict[str, Any]]] = {}
    for dimension, entries in payload.items():
        dimension_name = clean_text(dimension)
        if not dimension_name or not isinstance(entries, list) or not entries:
            continue
        valid_entries: List[Dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            common_name = clean_text(entry.get("common_name"))
            if common_name:
                valid_entries.append(dict(entry))
        if valid_entries:
            normalized[dimension_name] = valid_entries

    if not normalized:
        raise ValueError("Reaction context JSON contains no valid dimension entries.")
    return normalized


def infer_dimension_role(dimension: str, categorical_dimensions: Sequence[str]) -> str:
    dimension_lower = dimension.lower()
    if dimension in categorical_dimensions:
        return "categorical variable dimension to be ranked and clustered"
    if "product" in dimension_lower:
        return "reaction product / target outcome context"
    # TODO: 这一块的代码通用性较差，后续可以考虑用更系统的方式来定义和识别这些角色
    if any(token in dimension_lower for token in ("electrophile", "nucleophile", "substrate", "reactant", "aryl", "boron")):
        return "substrate or coupling-partner context"
    if any(token in dimension_lower for token in ("temp", "time", "condition")):
        return "operational reaction-condition context"
    return "additional reaction context dimension"


def summarize_entry_for_context(entry: Mapping[str, Any]) -> Dict[str, str]:
    common_name = clean_text(entry.get("common_name"))
    validation_confidence = clean_text(entry.get("validation_confidence")).lower() or clean_text(entry.get("status")) or "unknown"
    notes: List[str] = []
    if validation_confidence == "low":
        notes.append("low-confidence entry; treat cautiously")
    if common_name.lower() == "nothing":
        notes.append("intentional absence condition")
    if clean_text(entry.get("match_status")):
        notes.append(f"match_status={clean_text(entry.get('match_status'))}")
    return {
        "common_name": common_name,
        "iupac_name": clean_text(entry.get("iupac_name")), #没有键名会输出空字符串
        "standard_smiles": clean_text(entry.get("standard_smiles")),
        "validation_confidence": validation_confidence,
        "notes": "; ".join(notes),
    }


def build_reaction_context_summary(
    reaction_context_data: Mapping[str, Sequence[Mapping[str, Any]]],
    categorical_dimensions: Sequence[str],
) -> Dict[str, Any]:
    dimension_summaries: List[Dict[str, Any]] = []
    for dimension, entries in reaction_context_data.items():
        common_names = [clean_text(entry.get("common_name")) for entry in entries if clean_text(entry.get("common_name"))]
        dimension_summaries.append(
            {
                "dimension": dimension,
                "role": infer_dimension_role(dimension, categorical_dimensions),
                "candidate_count": len(entries),
                "candidate_common_names": common_names,
                "representative_entries": [summarize_entry_for_context(entry) for entry in entries[: min(3, len(entries))]],
            }
        )

    return {
        "reaction_dimensions": list(reaction_context_data.keys()),
        "categorical_dimensions_for_analysis": list(categorical_dimensions),
        "context_dimensions_only": [dimension for dimension in reaction_context_data if dimension not in set(categorical_dimensions)],
        "dimension_summaries": dimension_summaries,
    }


def build_dimension_prompt_entries(entries: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    prompt_entries: List[Dict[str, Any]] = []
    for entry in entries:
        common_name = clean_text(entry.get("common_name"))
        validation_confidence = clean_text(entry.get("validation_confidence")).lower() \
            or clean_text(entry.get("status")) \
                or "unknown"
        prompt_entry = {
            "common_name": common_name,
            "standard_smiles": clean_text(entry.get("standard_smiles")),
            "iupac_name": clean_text(entry.get("iupac_name")),
            "validation_confidence": validation_confidence,
            "special_note": "",
        }
        notes: List[str] = []
        if validation_confidence == "low":
            notes.append("This entry may be less reliable and should be treated cautiously.")
        if common_name.lower() == "nothing":
            notes.append("Treat this as an intentional absence condition, not as a normal chemical entity.")
        if not prompt_entry["iupac_name"] or prompt_entry["iupac_name"] == "No results found or matched.":
            notes.append("IUPAC identification is unavailable or unresolved.")
        prompt_entry["special_note"] = " ".join(notes)
        prompt_entries.append(prompt_entry)
    return prompt_entries


def choose_prompt_variant(run_index: int, mode: str) -> Tuple[int, str]:
    if mode == "fixed":
        return 0, PROMPT_VARIANTS[0]
    variant_index = run_index % len(PROMPT_VARIANTS)
    return variant_index, PROMPT_VARIANTS[variant_index]


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_temperature_list(value: str) -> List[float]:
    temperatures = []
    for item in parse_csv_list(value):
        try:
            temperatures.append(float(item))
        except ValueError as exc:
            raise ValueError(f"Invalid temperature value: {item}") from exc
    return temperatures


def choose_model_for_run(run_index: int, args: argparse.Namespace, settings: Any) -> str:
    if args.model:
        return args.model
    model_list = parse_csv_list(args.model_list)
    if model_list:
        return model_list[run_index % len(model_list)]
    return settings.model_name


def choose_temperature_for_run(run_index: int, temperatures: Sequence[float]) -> Optional[float]:
    if not temperatures:
        return None
    return temperatures[run_index % len(temperatures)]


def build_order_prompt_variant(
    data: Mapping[str, Sequence[Mapping[str, Any]]],
    reaction_context_summary: Mapping[str, Any],
    prompt_variant: str,
    prompt_variant_index: int,
) -> str:
    dimension_brief = []
    for dimension, entries in data.items():
        names = [clean_text(entry.get("common_name")) for entry in entries]
        dimension_brief.append(
            {
                "dimension": dimension,
                "candidate_count": len(entries),
                "candidate_examples": names[:5],
            }
        )

    return f"""
You are analyzing candidate variables for one specific synthetic reaction.

Prompt variant {prompt_variant_index}: {prompt_variant}

Categorical dimensions to be ranked:
{json_dump(dimension_brief)}

Compact reaction-level context for the same reaction:
{json_dump(reaction_context_summary)}

Task:
1. Rank these categorical dimensions by importance for this specific reaction outcome.
2. Use chemically grounded reasoning focused on:
   - indispensability,
   - impact on yield,
   - impact on rate,
   - impact on selectivity,
   - catalyst activation / deactivation,
   - substrate compatibility and reaction medium effects.
3. Use the broader reaction-level context, including substrate / product / overall condition space, to support the ranking.
4. You may use web search for general chemistry knowledge if available.

Return valid JSON only in this exact high-level structure:
{{
  "ordered_dimensions": ["dimension_1", "dimension_2", "..."],
  "dimension_reasoning": [
    {{
      "dimension": "dimension_name",
      "rank": 1,
      "reason": "brief chemically grounded explanation"
    }}
  ],
  "overall_summary": "2-4 sentence summary"
}}

Requirements:
- Include every provided dimension exactly once in ordered_dimensions.
- Keep the reasoning concise but chemically meaningful.
- Do not invent extra dimensions.
""".strip()


def build_partition_prompt_variant(
    dimension: str,
    entries: Sequence[Mapping[str, Any]],
    ordered_dimensions: Sequence[str],
    reaction_context_summary: Mapping[str, Any],
    prompt_variant: str,
    prompt_variant_index: int,
    max_clusters_per_dimension: int,
) -> str:
    prompt_entries = build_dimension_prompt_entries(entries)
    candidate_names = [entry["common_name"] for entry in prompt_entries]
    return f"""
You are clustering candidate substances for the reaction-variable dimension "{dimension}".

Prompt variant {prompt_variant_index}: {prompt_variant}

All categorical dimensions ranked by overall importance:
{json_dump(list(ordered_dimensions))}

Candidate entries for this dimension, in the order to consider for this run:
{json_dump(prompt_entries)}

Canonical candidate common_name list:
{json_dump(candidate_names)}

Compact reaction-level context for the same reaction:
{json_dump(reaction_context_summary)}

Task:
1. Keep the original framework: directly cluster these candidates according to reaction-relevant physicochemical properties.
2. Identify differentiating properties that matter for "{dimension}" in this reaction context.
3. Cluster candidates into chemically interpretable groups based on expected reaction behavior.
4. Use no more than {max_clusters_per_dimension} clusters. One cluster is allowed if chemically reasonable.
5. If a candidate is named "Nothing", treat it as an intentional absence condition, not as a normal molecule.
6. Keep low-confidence entries but treat them cautiously.

Return valid JSON only in this exact high-level structure:
{{
  "dimension": "{dimension}",
  "dimension_role_summary": "short summary",
  "key_physicochemical_properties": [
    {{
      "property": "property name",
      "why_it_matters": "why it matters in this reaction dimension"
    }}
  ],
  "clustering_basis": "short statement of the basis used for clustering",
  "clusters": [
    {{
      "cluster_name": "cluster name",
      "rationale": "why these members belong together",
      "members": ["common_name_1", "common_name_2"]
    }}
  ]
}}

Requirements:
- Every candidate common_name from the canonical list must appear exactly once across all clusters.
- Cluster members must use common_name only.
- Do not output SMILES, IUPAC names, InChI, or other attributes in cluster members.
- Do not invent, omit, rename, or normalize candidate names.
- Keep clusters chemically interpretable instead of mechanically balanced.
""".strip()


def call_model(
    client: OpenAI,
    model_name: str,
    prompt: str,
    use_web_search: bool,
    temperature: Optional[float] = None,
) -> str:
    input_payload = [
        {
            "role": "system",
            "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [{"type": "input_text", "text": prompt}],
        },
    ]

    tools = [{"type": "web_search_preview"}] if use_web_search else None
    kwargs: Dict[str, Any] = {
        "model": model_name,
        "input": input_payload,
    }
    if tools:
        kwargs["tools"] = tools
    if temperature is not None:
        kwargs["temperature"] = temperature

    try:
        response = client.responses.create(**kwargs)
    except Exception as exc:
        if temperature is not None:
            logger.warning("Responses API rejected or failed with temperature={}, retrying without temperature: {}", temperature, exc)
            kwargs.pop("temperature", None)
            try:
                response = client.responses.create(**kwargs)
            except Exception as retry_exc:
                if tools:
                    logger.warning("Responses API call with web search failed, retrying without tools: {}", retry_exc)
                    kwargs.pop("tools", None)
                    response = client.responses.create(**kwargs)
                else:
                    raise
        elif tools:
            logger.warning("Responses API call with web search failed, retrying without tools: {}", exc)
            kwargs.pop("tools", None)
            response = client.responses.create(**kwargs)
        else:
            raise
    return extract_response_text(response)


def extract_response_text(response: Any) -> str:
    output_text = clean_text(getattr(response, "output_text", ""))
    if output_text:
        return output_text

    chunks: List[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = clean_text(getattr(content, "text", ""))
            if text:
                chunks.append(text)
    joined = "\n".join(chunk for chunk in chunks if chunk)
    if joined:
        return joined
    raise ValueError("No text content returned from Responses API.")


# 尝试从模型返回的文本里，提取出有效的 JSON 负载，支持多种常见的格式和包裹方式（例如 fenced code blocks），并进行基本的清洗和验证
def extract_json_payload(text: str) -> Any:
    candidates = []
    fenced_blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    fenced_blocks += re.findall(r"```\s*(.*?)```", text, flags=re.DOTALL)
    candidates.extend(block.strip() for block in fenced_blocks if block.strip())
    candidates.append(text.strip())

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        candidates.append(text[first_bracket : last_bracket + 1])

    seen = set()
    for candidate in candidates:
        stripped = candidate.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Failed to extract valid JSON from model response: {text[:400]}")


def normalize_dimension_order(dimensions: Sequence[str], ranked_dimensions: Sequence[str]) -> List[str]:
    input_dimensions = list(dimensions)
    seen = set()
    ordered: List[str] = []
    for dimension in ranked_dimensions:
        if dimension in input_dimensions and dimension not in seen:
            ordered.append(dimension)
            seen.add(dimension)
    for dimension in input_dimensions:
        if dimension not in seen:
            ordered.append(dimension)
    return ordered


def parse_order_response(text: str, dimensions: Sequence[str]) -> Dict[str, Any]:
    payload = extract_json_payload(text)
    if not isinstance(payload, Mapping):
        raise ValueError("Order response JSON must be an object.")

    ordered_dimensions = payload.get("ordered_dimensions", [])
    if not isinstance(ordered_dimensions, list):
        raise ValueError("ordered_dimensions must be a list.")
    ordered_dimensions = normalize_dimension_order(dimensions, [clean_text(item) for item in ordered_dimensions])

    reasoning_by_dimension: Dict[str, str] = {}
    for item in payload.get("dimension_reasoning", []) or []:
        if not isinstance(item, Mapping):
            continue
        dimension = clean_text(item.get("dimension"))
        reason = clean_text(item.get("reason"))
        if dimension:
            reasoning_by_dimension[dimension] = reason

    return {
        "ordered_dimensions": ordered_dimensions,
        "dimension_reasoning": reasoning_by_dimension,
        "overall_summary": clean_text(payload.get("overall_summary")),
        "raw_response": text,
    }


def normalize_property_list(payload: Any) -> List[Dict[str, str]]:
    properties: List[Dict[str, str]] = []
    if not isinstance(payload, list):
        return properties
    for item in payload:
        if not isinstance(item, Mapping):
            continue
        prop = clean_text(item.get("property"))
        why = clean_text(item.get("why_it_matters"))
        if prop:
            properties.append({"property": prop, "why_it_matters": why})
    return properties


def parse_partition_response(text: str, dimension: str, allowed_names: Sequence[str]) -> Dict[str, Any]:
    payload = extract_json_payload(text)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Partition response for {dimension} must be an object.")
    return normalize_partition_payload(payload, text, dimension, allowed_names)


    """
    Normalize_partition_payload函数:
    把 LLM 返回的聚类 JSON“规范化/修复”，
    确保：成员名合法、不能重复、不能漏人；
    并生成两种输出格式（机器用 + 人看的摘要），
    同时记录修复日志
    """
def normalize_partition_payload(
    payload: Mapping[str, Any],
    raw_response: str,
    dimension: str,
    allowed_names: Sequence[str],
) -> Dict[str, Any]:
    allowed_name_set = set(allowed_names) #变量维度下“合法候选common_name”列表转成集合，方便后续快速查验成员是否合法
    assigned = set()
    clusters_for_json: List[List[str]] = []
    clusters_for_summary: List[Dict[str, Any]] = []
    repairs: List[Dict[str, Any]] = [] # 记录修复/丢弃日志

    for cluster_index, cluster in enumerate(payload.get("clusters", []) or [], start=1):
        if not isinstance(cluster, Mapping):
            repairs.append({"operation": "ignored_non_object_cluster", "cluster_index": cluster_index})
            continue
        members = []
        for member in cluster.get("members", []) or []:
            name = clean_text(member)
            if not name or name not in allowed_name_set:
                repairs.append({"operation": "ignored_unknown_member", "member": name, "cluster_index": cluster_index})
                continue
            if name in assigned:
                repairs.append({"operation": "ignored_duplicate_member", "member": name, "cluster_index": cluster_index})
                continue
            members.append(name)
            assigned.add(name)
        if not members:
            continue
        clusters_for_json.append(members)
        clusters_for_summary.append(
            {
                "cluster_name": clean_text(cluster.get("cluster_name")) or f"{dimension} cluster {len(clusters_for_summary) + 1}",
                "rationale": clean_text(cluster.get("rationale")),
                "members": members,
            }
        )

    missing = [name for name in allowed_names if name not in assigned]
    if missing:
        repairs.append({"operation": "assigned_missing_candidates_to_fallback_cluster", "members": missing})
        clusters_for_json.append(missing)
        clusters_for_summary.append(
            {
                "cluster_name": "Unassigned / fallback cluster",
                "rationale": "These candidates were not clearly assigned by the model response and were grouped conservatively.",
                "members": missing,
            }
        )

    if not clusters_for_json:
        repairs.append({"operation": "created_single_fallback_cluster", "members": list(allowed_names)})
        clusters_for_json = [list(allowed_names)]
        clusters_for_summary = [
            {
                "cluster_name": "Fallback cluster",
                "rationale": "No valid model clusters were parsed.",
                "members": list(allowed_names),
            }
        ]

    return {
        "dimension": dimension,
        "dimension_role_summary": clean_text(payload.get("dimension_role_summary")),
        "key_physicochemical_properties": normalize_property_list(payload.get("key_physicochemical_properties")),
        "clustering_basis": clean_text(payload.get("clustering_basis")),
        "clusters_for_json": clusters_for_json,
        "clusters_for_summary": clusters_for_summary,
        "raw_response": raw_response,
        "repairs": repairs,
        "n_clusters": len(clusters_for_json),
    }


def repair_json_prompt(original_prompt: str, response_text: str) -> str:
    return f"""
The previous response could not be parsed as valid JSON.

Original task:
{original_prompt}

Invalid response:
{response_text[:3000]}

Return only valid JSON that satisfies the original schema and constraints. 
Do not include Markdown fences or explanatory text.
""".strip()


"""perturb_entries_summary_
这个函数用来改变候选条目（entries）的顺序，
以便在多次运行（n_runs）里让 LLM 看到不同顺序，
从而减少“顺序偏置”，也能让共识聚类更稳健。
"""
def perturb_entries(
    entries: Sequence[Mapping[str, Any]],
    mode: str,
    run_index: int,
    dimension: str,
    random_seed: int,
) -> Tuple[List[Dict[str, Any]], str]:
    copied = [dict(entry) for entry in entries]
    if mode == "fixed":
        return copied, "fixed"
    if mode == "reverse":
        return list(reversed(copied)), "reverse"
    if mode == "cycle": # 平移模式，步数由run_index决定，保证每次运行的顺序都不一样，但又不是完全随机的
        if not copied:
            return copied, "cycle_shift_0"
        shift = run_index % len(copied)
        return copied[shift:] + copied[:shift], f"cycle_shift_{shift}"
    if mode == "shuffle": # 随机模式，每次运行都完全随机打乱顺序，增加多样性，但随机种子数要固定，保证结果可复现
        # 生成一个基于随机种子、运行索引和维度名称的随机数生成器，保证每次运行的顺序都不一样，但同样的输入会得到同样的顺序
        rng = random.Random(f"{random_seed}:{run_index}:{dimension}") 
        rng.shuffle(copied)
        return copied, "seeded_shuffle"
    raise ValueError(f"Unsupported candidate-order mode: {mode}")

#TODO: dry_run放的位置有些靠中间，不合适。
def dry_run_order(data: Mapping[str, Sequence[Mapping[str, Any]]], run_index: int) -> Dict[str, Any]:
    priority = {
        "Catalyst": 100,
        "Ligand": 90,
        "Base": 80,
        "Additive": 70,
        "Aux_catalyst": 68,
        "Acid": 66,
        "Electrophile": 65,
        "Nucleophile": 63,
        "Solvent": 60,
        "Reaction Temp&Time": 40,
    }
    dimensions = list(data.keys())
    if run_index % 2 == 0:
        ordered_dimensions = sorted(dimensions, key=lambda item: (-priority.get(item, 50), dimensions.index(item)))
    else:
        ordered_dimensions = sorted(dimensions, key=lambda item: (-priority.get(item, 50), -dimensions.index(item)))
    reasoning = {
        dimension: "Dry-run heuristic ranking based on typical reaction-design leverage for this variable class."
        for dimension in ordered_dimensions
    }
    return {
        "ordered_dimensions": ordered_dimensions,
        "dimension_reasoning": reasoning,
        "overall_summary": "Dry-run mode: ranking generated heuristically without external model calls.",
        "raw_response": "",
    }


def dry_run_partition(
    dimension: str,
    entries: Sequence[Mapping[str, Any]],
    run_index: int,
    max_clusters_per_dimension: int,
) -> Dict[str, Any]:
    names = [clean_text(entry.get("common_name")) for entry in entries if clean_text(entry.get("common_name"))]
    nothing_members = [name for name in names if name.lower() == "nothing"]
    other_members = [name for name in names if name.lower() != "nothing"]

    if not other_members:
        clusters = [nothing_members] if nothing_members else [names]
    else:
        base_k = min(max_clusters_per_dimension, max(1, min(len(other_members), 2 + (run_index % 3))))
        clusters = [[] for _ in range(base_k)]
        for index, name in enumerate(other_members):
            clusters[index % base_k].append(name)
        clusters = [cluster for cluster in clusters if cluster]
        if nothing_members:
            if len(clusters) < max_clusters_per_dimension:
                clusters.append(nothing_members)
            else:
                clusters[-1].extend(nothing_members)

    payload = {
        "dimension": dimension,
        "dimension_role_summary": "Dry-run fallback summary.",
        "key_physicochemical_properties": [
            {
                "property": "Reaction-relevant physicochemical profile",
                "why_it_matters": "Dry-run mode perturbs candidate order and creates deterministic pseudo-clusters only for validation.",
            }
        ],
        "clustering_basis": "Dry-run deterministic pseudo-clustering.",
        "clusters": [
            {
                "cluster_name": f"Dry-run cluster {index}",
                "rationale": "Deterministic validation cluster.",
                "members": cluster,
            }
            for index, cluster in enumerate(clusters, start=1)
        ],
    }
    return normalize_partition_payload(payload, "", dimension, names)


def run_single_consensus_attempt(
    run_index: int,
    args: argparse.Namespace,
    client: Optional[OpenAI],
    model_name: str,
    temperature: Optional[float],
    data: Mapping[str, Sequence[Mapping[str, Any]]],
    reaction_context_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    prompt_variant_index, prompt_variant = choose_prompt_variant(run_index, args.prompt_variant_mode)
    run_record: Dict[str, Any] = {
        "run_index": run_index + 1,
        "model": model_name,
        "temperature": temperature,
        "prompt_variant_index": prompt_variant_index,
        "prompt_variant": prompt_variant,
        "candidate_order_variants": {},
        "order": None,
        "partitions": {},
        "errors": [],
        "fallback_or_repair_operations": [],
    }

    if args.dry_run:
        order_result = dry_run_order(data, run_index)
    else:
        if client is None:
            raise RuntimeError("openai package is not installed; use --dry-run or install the OpenAI SDK.")
        order_prompt = build_order_prompt_variant(
            data, 
            reaction_context_summary, 
            prompt_variant, 
            prompt_variant_index
        )
        try:
            response_text = call_model(
                client,
                model_name,
                order_prompt,
                use_web_search=not args.no_web_search,
                temperature=temperature,
            )
            order_result = parse_order_response(response_text, list(data.keys()))
        except Exception as exc:
            logger.warning("Run {} order parse/API failed; retrying with repair prompt: {}", run_index + 1, exc)
            run_record["errors"].append({"stage": "order", "error": str(exc)})
            repair_text = call_model(
                client,
                model_name,
                repair_json_prompt(order_prompt, response_text if "response_text" in locals() else str(exc)),
                use_web_search=False,
                temperature=temperature,
            )
            order_result = parse_order_response(repair_text, list(data.keys()))
            run_record["fallback_or_repair_operations"].append({"stage": "order", "operation": "json_repair_retry"})

    run_record["order"] = order_result
    ordered_dimensions = order_result["ordered_dimensions"]

    for dimension in ordered_dimensions:
        canonical_entries = data[dimension]
        perturbed_entries, perturbation_label = perturb_entries(
            canonical_entries,
            mode=args.candidate_order_mode,
            run_index=run_index,
            dimension=dimension,
            random_seed=args.random_seed,
        )
        run_record["candidate_order_variants"][dimension] = {
            "mode": args.candidate_order_mode,
            "variant": perturbation_label,
            "prompt_order": [clean_text(entry.get("common_name")) for entry in perturbed_entries],
        }

        if args.dry_run:
            partition_result = dry_run_partition(
                dimension,
                perturbed_entries,
                run_index,
                args.max_clusters_per_dimension,
            )
        else:
            partition_prompt = build_partition_prompt_variant(
                dimension,
                perturbed_entries,
                ordered_dimensions,
                reaction_context_summary,
                prompt_variant,
                prompt_variant_index,
                args.max_clusters_per_dimension,
            )
            allowed_names = [clean_text(entry.get("common_name")) for entry in canonical_entries]
            try:
                response_text = call_model(
                    client,
                    model_name,
                    partition_prompt,
                    use_web_search=not args.no_web_search,
                    temperature=temperature,
                )
                partition_result = parse_partition_response(response_text, dimension, allowed_names)
            except Exception as exc:
                logger.warning("Run {} partition parse/API failed for {}; retrying with repair prompt: {}", run_index + 1, dimension, exc)
                run_record["errors"].append({"stage": "partition", "dimension": dimension, "error": str(exc)})
                repair_text = call_model(
                    client,
                    model_name,
                    repair_json_prompt(partition_prompt, response_text if "response_text" in locals() else str(exc)),
                    use_web_search=False,
                    temperature=temperature,
                )
                partition_result = parse_partition_response(repair_text, dimension, allowed_names)
                partition_result["repairs"].append({"operation": "json_repair_retry"})

        for repair in partition_result.get("repairs", []):
            run_record["fallback_or_repair_operations"].append(
                {"stage": "partition", "dimension": dimension, **repair}
            )
        run_record["partitions"][dimension] = partition_result

    return run_record


"""build_order_consensus:
它把多次 LLM 给出的“维度重要性排序”合并成一个共识排序：
用 Borda 计分得到总排名，
同时输出一张两两对比投票表（pairwise votes）用于诊断稳定性。
"""
def build_order_consensus(
    order_results: Sequence[Mapping[str, Any]],
    dimensions: Sequence[str],
) -> Tuple[List[str], pd.DataFrame, Dict[str, int]]:
    if len(order_results) < 2:
        raise ValueError("At least 2 successful order runs are required for order consensus.")

    scores = {dimension: 0 for dimension in dimensions}
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int) # 用来统计“两两比较”：例如记录 (A, B) 出现了多少次 “A 排在 B 前面”。
    dimension_set = set(dimensions)
    n_dimensions = len(dimensions)

    for order_result in order_results:
        ordered = normalize_dimension_order(dimensions, order_result.get("ordered_dimensions", []))
        rank = {dimension: index for index, dimension in enumerate(ordered)}
        for dimension in dimensions:
            scores[dimension] += n_dimensions - rank[dimension] # 名次越靠前，加分越多
        for dimension_a in dimensions:
            for dimension_b in dimensions:
                if dimension_a == dimension_b:
                    continue
                if dimension_a in dimension_set \
                    and dimension_b in dimension_set \
                        and rank[dimension_a] < rank[dimension_b]: # 两两比较计数：如果 A 排在 B 前面，就给 (A, B) 计数加1
                    pair_counts[(dimension_a, dimension_b)] += 1

    consensus_order = sorted(
        dimensions, 
        key=lambda dimension: (-scores[dimension], dimensions.index(dimension)) #二元组第一项相同时，比第二项（原始顺序）
    )
    rows = []
    for index, dimension_a in enumerate(dimensions):
        for dimension_b in dimensions[index + 1 :]:  # 枚举每一对无序对（a,b），只取上三角，避免重复（不同时统计 a-b 和 b-a）
            a_before_b = pair_counts[(dimension_a, dimension_b)]
            b_before_a = pair_counts[(dimension_b, dimension_a)]
            if a_before_b >= b_before_a:
                preference = f"{dimension_a} before {dimension_b}"
                frequency = a_before_b / len(order_results)
            else:
                preference = f"{dimension_b} before {dimension_a}"
                frequency = b_before_a / len(order_results)
            rows.append(
                {
                    "dimension_a": dimension_a,
                    "dimension_b": dimension_b,
                    "n_a_ranked_before_b": a_before_b,
                    "n_b_ranked_before_a": b_before_a,
                    "consensus_preference": preference,
                    "preference_frequency": frequency,
                }
            )
    return consensus_order, pd.DataFrame(rows), scores


    """partition_to_labels
    它把“聚类结果 partition（若干个 cluster，每个 cluster 是成员列表）”转换成一个字典映射：
    成员名 -> cluster_id；如果有成员没被分到任何 cluster，就给它分配一个独立的兜底标签。

    聚类结果，例如：
    外层是 cluster 列表，内层是成员名列表。
    canonical_items：该维度下“标准成员列表”（你希望最终考虑的全集），比如 ["A","B","C","D"]。
    返回：Dict[str, int]，例如 {"A":0, "B":0, "C":1, "D":2}。
    """
def partition_to_labels(
        partition: Sequence[Sequence[str]], 
        canonical_items: Sequence[str]
    ) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    for cluster_id, cluster in enumerate(partition):
        for member in cluster:
            if member not in labels:
                labels[member] = cluster_id
    fallback_label = len(partition) # 兜底标签，从现有 cluster 数量开始递增，确保不会和已有 cluster_id 冲突
    for item in canonical_items:
        if item not in labels:
            labels[item] = fallback_label
            fallback_label += 1
    return labels


    """
    给定多次运行得到的若干个聚类结果（partitions），
    它统计任意两个候选在多少次运行中被分到同一类，
    形成 co-association 矩阵（频率矩阵）以及对应的 计数矩阵。
    """
def build_coassociation_matrix(
    partitions: Sequence[Sequence[Sequence[str]]],
    canonical_items: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    n_items = len(canonical_items)
    same_counts = np.zeros((n_items, n_items), dtype=int)  # 创建一个全 0 的整型矩阵
    # 把每个 partition 转成“成员 -> 标签”的映射
    label_maps = [partition_to_labels(partition, canonical_items) for partition in partitions]
    # 逐个 run 累计“两两同组”次数
    for label_map in label_maps:
        labels = [label_map[item] for item in canonical_items]
        for i in range(n_items):
            for j in range(n_items):
                if labels[i] == labels[j]:
                    same_counts[i, j] += 1
    # 计数矩阵 -> 频率矩阵（co-association）
    coassociation = same_counts.astype(float) / len(label_maps)
    np.fill_diagonal(coassociation, 1.0) # 强制修正对角线为 1
    np.fill_diagonal(same_counts, len(label_maps)) # 同样修正计数矩阵对角线为总 run 数，保持一致性
    return coassociation, same_counts


    """
    根据用户参数 --target-clusters（固定数字或 auto）和多次运行得到的 cluster 数量，
    选出最终共识聚类要用的目标簇数 k，
    并把 k 限制在合理范围内。
    """
def choose_target_k(
    target_clusters: str,
    run_cluster_counts: Sequence[int], # 每次 run 模型输出的 cluster 数量
    n_items: int,
    max_clusters_per_dimension: int, # 每个维度允许的最大簇数
) -> int:
    if n_items <= 1:
        return 1
    if target_clusters.strip().lower() == "auto":
        raw_k = int(
            round(
                float(
                    np.median(np.asarray(run_cluster_counts, dtype=float))
                )
            )
        ) # 如果用户选择 auto，就用多次运行的 cluster 数量的中位数作为 k 的初始值
    else:
        try:
            raw_k = int(target_clusters)
        except ValueError as exc:
            raise ValueError(f"--target-clusters must be 'auto' or an integer, got {target_clusters!r}") from exc
    return max(1, min(raw_k, max_clusters_per_dimension, n_items)) # raw_k限制在1和 n_items 以及 max_clusters_per_dimension 之间，确保 k 合理


    """
    把 co-association 相似度矩阵 转成 距离矩阵，
    然后用 层次聚类（AgglomerativeClustering） 
    在“预先计算好的距离”上做聚类，得到每个 item 的 cluster 标签。
    """
def consensus_cluster_from_matrix(
    coassociation: np.ndarray, 
    k: int, # 目标簇数
    linkage: str
) -> np.ndarray:
    n_items = coassociation.shape[0]
    if n_items == 1:
        return np.zeros(1, dtype=int)
    k = max(1, min(k, n_items))
    if k == 1:
        return np.zeros(n_items, dtype=int)

    distance = 1.0 - coassociation
    np.fill_diagonal(distance, 0.0) # 强制修正距离矩阵对角线为 0，确保每个 item 与自己距离为 0
    # 构建层次聚类模型，
    # 注意 AgglomerativeClustering 在不同版本的 sklearn 中参数名称可能不同（metric vs affinity），因此使用
    try:
        model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage=linkage)
    except TypeError:
        model = AgglomerativeClustering(n_clusters=k, affinity="precomputed", linkage=linkage)
    return model.fit_predict(distance) # 用距离矩阵你和层次聚类，并返回每个item的簇标签


    """
    它把“每个 item 的标签数组 labels（item→cluster_id）”
    反转换成“聚类结果 partition”（cluster 列表，每个 cluster 是成员名列表），
    并按 canonical_items 的原始顺序给 cluster 排序以保证输出稳定
    """
def labels_to_partition(
        labels: Sequence[int], 
        canonical_items: Sequence[str]
    ) -> List[List[str]]:
    grouped: Dict[int, List[str]] = defaultdict(list)
    for item, label in zip(canonical_items, labels):
        grouped[int(label)].append(item)
    clusters = list(grouped.values())
    clusters.sort(key=lambda cluster: min(canonical_items.index(item) for item in cluster))
    return clusters


    """
    对某个具体维度 dimension，收集多次 run 的聚类结果 → 
    计算 co-association 矩阵 → 
    选择目标簇数 k → 
    用层次聚类得到最终共识分区 partition，并返回一些稳定性统计信息。
    """
def build_consensus_partition_for_dimension(
    dimension: str,
    run_records: Sequence[Mapping[str, Any]],
    canonical_items: Sequence[str],
    target_clusters: str,
    max_clusters_per_dimension: int,
    linkage: str,
) -> Dict[str, Any]:
    successful_partitions: List[List[List[str]]] = []
    run_cluster_counts: List[int] = []
    for run_record in run_records:
        partition_result = run_record.get("partitions", {}).get(dimension)
        if not isinstance(partition_result, Mapping):
            continue
        clusters = partition_result.get("clusters_for_json", [])
        if not isinstance(clusters, list) or not clusters:
            continue
        successful_partitions.append([[clean_text(member) for member in cluster] for cluster in clusters])
        run_cluster_counts.append(len(clusters))

    if len(successful_partitions) < 2:
        raise ValueError(
            f"Dimension {dimension} has only {len(successful_partitions)} successful partition runs; at least 2 are required."
        )

    coassociation, same_counts = build_coassociation_matrix(successful_partitions, canonical_items)
    k = choose_target_k(target_clusters, run_cluster_counts, len(canonical_items), max_clusters_per_dimension)
    labels = consensus_cluster_from_matrix(coassociation, k, linkage)
    partition = labels_to_partition(labels, canonical_items)

    # 计算非对角线统计量，用来衡量稳定性
    off_diag_values = coassociation[~np.eye(len(canonical_items), dtype=bool)]
    return {
        "dimension": dimension,
        "partition": partition,
        "selected_k": len(partition),
        "requested_k": k,
        "n_successful_runs": len(successful_partitions),
        "run_cluster_counts": run_cluster_counts,
        "coassociation": coassociation,
        "same_counts": same_counts,
        "avg_offdiag_coassociation": float(np.mean(off_diag_values)) if len(off_diag_values) else 1.0,
        "min_offdiag_coassociation": float(np.min(off_diag_values)) if len(off_diag_values) else 1.0,
        "max_offdiag_coassociation": float(np.max(off_diag_values)) if len(off_diag_values) else 1.0,
    }


def save_consensus_matrix_csv(
    path: Path,
    consensus_by_dimension: Mapping[str, Mapping[str, Any]],
    canonical_items_by_dimension: Mapping[str, Sequence[str]],
) -> None:
    rows: List[Dict[str, Any]] = []
    for dimension, result in consensus_by_dimension.items():
        items = canonical_items_by_dimension[dimension]
        matrix = result["coassociation"]
        same_counts = result["same_counts"]
        n_runs = int(result["n_successful_runs"])
        for i, item_i in enumerate(items):
            for j, item_j in enumerate(items):
                rows.append(
                    {
                        "dimension": dimension,
                        "item_i": item_i,
                        "item_j": item_j,
                        "coassociation": float(matrix[i, j]),
                        "n_runs": n_runs,
                        "same_cluster_count": int(same_counts[i, j]),
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False)


def short_label(text: str, max_chars: int = 10) -> str:
    text = str(text)
    return text if len(text) <= max_chars else text[:max_chars]


def sanitize_filename(text: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return sanitized.strip("_") or "dimension"


def _annotation_fontsize(n_items: int) -> int:
    if n_items <= 8:
        return 8
    if n_items <= 15:
        return 6
    return 5


def _draw_coassociation_heatmap(
    axis: Any,
    figure: Any,
    matrix: np.ndarray,
    items: Sequence[str],
    title: str,
    sns: Any,
    show_colorbar: bool = True,
) -> None:
    n_items = len(items)
    display_labels = [short_label(item) for item in items]
    annot_fontsize = _annotation_fontsize(n_items)
    x_rotation = 45 if n_items <= 8 else 75
    frame = pd.DataFrame(matrix, index=display_labels, columns=display_labels)
    if sns is not None:
        sns.heatmap(
            frame,
            ax=axis,
            annot=True,
            fmt=".2f",
            annot_kws={"size": annot_fontsize},
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
            cbar=show_colorbar,
            square=True,
            linewidths=0.4,
            linecolor="white",
        )
    else:
        image = axis.imshow(matrix, cmap="coolwarm", vmin=0.0, vmax=1.0)
        if show_colorbar:
            figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_xticks(range(n_items), display_labels, rotation=x_rotation, ha="right")
        axis.set_yticks(range(n_items), display_labels, rotation=0)
        for row_idx in range(matrix.shape[0]):
            for col_idx in range(matrix.shape[1]):
                axis.text(
                    col_idx,
                    row_idx,
                    f"{matrix[row_idx, col_idx]:.2f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=annot_fontsize,
                )
    axis.set_title(title)
    axis.tick_params(axis="x", labelrotation=x_rotation, labelsize=8)
    axis.tick_params(axis="y", labelrotation=0, labelsize=8)
    axis.set_xlabel("")
    axis.set_ylabel("")


def save_consensus_heatmap(
    path: Path,
    consensus_by_dimension: Mapping[str, Mapping[str, Any]],
    canonical_items_by_dimension: Mapping[str, Sequence[str]],
) -> List[Path]:
    mpl_cache_dir = Path("/tmp") / "chemboss_consensus_mpl_cache"
    mpl_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        import seaborn as sns
    except ImportError:
        sns = None

    dimensions = list(consensus_by_dimension)
    dimension_paths: List[Path] = []

    for dimension in dimensions:
        items = list(canonical_items_by_dimension[dimension])
        n_items = len(items)
        matrix = np.asarray(consensus_by_dimension[dimension]["coassociation"], dtype=float)
        cell_size = 0.55
        min_fig_size = 5.5
        max_fig_size = 18.0
        fig_width = min(max(min_fig_size, n_items * cell_size + 3.5), max_fig_size)
        fig_height = min(max(min_fig_size, n_items * cell_size + 2.8), max_fig_size)
        figure, axis = plt.subplots(1, 1, figsize=(fig_width, fig_height), constrained_layout=True)
        _draw_coassociation_heatmap(axis, figure, matrix, items, dimension, sns, show_colorbar=True)
        dimension_path = path.with_name(f"{path.stem}_{sanitize_filename(dimension)}{path.suffix}")
        figure.savefig(dimension_path, dpi=300, bbox_inches="tight")
        plt.close(figure)
        dimension_paths.append(dimension_path)

    n_cols = min(2, len(dimensions))
    n_rows = int(math.ceil(len(dimensions) / n_cols))
    panel_sizes = [
        min(max(4.5, len(canonical_items_by_dimension[dimension]) * 0.45 + 2.0), 12.0)
        for dimension in dimensions
    ]
    fig_width = max(6.0 * n_cols, max(panel_sizes) * n_cols * 0.85)
    fig_height = sum(max(panel_sizes[row * n_cols : (row + 1) * n_cols]) for row in range(n_rows))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height), constrained_layout=True)
    axes_array = np.asarray(axes).reshape(-1)

    for axis, dimension in zip(axes_array, dimensions):
        items = list(canonical_items_by_dimension[dimension])
        matrix = np.asarray(consensus_by_dimension[dimension]["coassociation"], dtype=float)
        _draw_coassociation_heatmap(axis, fig, matrix, items, dimension, sns, show_colorbar=True)

    for axis in axes_array[len(dimensions) :]:
        axis.set_visible(False)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Regenerated combined consensus heatmap: {}", path)
    for dimension_path in dimension_paths:
        logger.info("Regenerated dimension consensus heatmap: {}", dimension_path)
    return dimension_paths


def save_partition_summary_csv(
    path: Path,
    consensus_partition: Mapping[str, Sequence[Sequence[str]]],
) -> None:
    rows: List[Dict[str, Any]] = []
    for dimension, clusters in consensus_partition.items():
        for cluster_index, cluster in enumerate(clusters, start=1):
            for member in cluster:
                rows.append(
                    {
                        "dimension": dimension,
                        "consensus_cluster_id": cluster_index,
                        "member": member,
                        "cluster_size": len(cluster),
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_chinese_markdown_report(
    path: Path,
    args: argparse.Namespace,
    input_path: Path,
    reaction_context_path: Path,
    model_names_used: Sequence[str],
    consensus_order: Sequence[str],
    order_scores: Mapping[str, int],
    consensus_by_dimension: Mapping[str, Mapping[str, Any]],
    consensus_partition: Mapping[str, Sequence[Sequence[str]]],
    output_files: Sequence[Path],
) -> None:
    lines = [
        "# LLM 变量空间共识聚类报告",
        "",
        "## 1. 分析目的",
        "",
        "本分析保留原始框架：针对每个反应变量维度，直接让 LLM 根据反应相关的物理化学性质对候选物进行聚类。新的增强点是加入轻量级共识层：多次独立 LLM 聚类、构建 co-association 矩阵，再通过层次聚类得到最终共识分区，从而降低单次输出随机性的影响。",
        "",
        "## 2. 方法概述",
        "",
        "- 原始方法：输入某个变量维度的候选列表，LLM 直接输出该维度的 cluster JSON。",
        "- 增强方法：执行多次 LLM 聚类，统计任意两个候选在同一 cluster 中出现的频率，形成 co-association 矩阵，再基于该矩阵进行层次聚类。",
        "- Co-association 值 C[i,j] 表示两个候选在 M 次运行中被分到同一 cluster 的频率。",
        "",
        "## 3. 输入与参数",
        "",
        f"- input JSON: `{input_path}`",
        f"- reaction context JSON: `{reaction_context_path}`",
        f"- 运行次数 M: `{args.n_runs}`",
        f"- 使用模型: `{', '.join(model_names_used)}`",
        f"- prompt variant mode: `{args.prompt_variant_mode}`",
        f"- candidate order mode: `{args.candidate_order_mode}`",
        f"- consensus linkage: `{args.consensus_linkage}`",
        f"- target clusters: `{args.target_clusters}`",
        f"- max clusters per dimension: `{args.max_clusters_per_dimension}`",
        f"- dry run: `{args.dry_run}`",
        "",
        "## 4. 变量维度共识排序结果",
        "",
        "共识排序使用 Borda scoring，并用 pairwise majority preferences 作为诊断输出。",
        "",
    ]
    for rank, dimension in enumerate(consensus_order, start=1):
        lines.append(f"{rank}. `{dimension}`，Borda score = `{order_scores.get(dimension, 0)}`")

    lines.extend(["", "## 5. 各变量维度的共识聚类结果", ""])
    for dimension in consensus_order:
        if dimension not in consensus_by_dimension:
            continue
        result = consensus_by_dimension[dimension]
        clusters = consensus_partition[dimension]
        lines.append(f"### {dimension}")
        lines.append(f"- 候选数量: `{sum(len(cluster) for cluster in clusters)}`")
        lines.append(f"- selected k: `{result['selected_k']}`")
        lines.append(f"- 平均 off-diagonal co-association: `{result['avg_offdiag_coassociation']:.3f}`")
        lines.append(f"- 最小 / 最大 off-diagonal co-association: `{result['min_offdiag_coassociation']:.3f}` / `{result['max_offdiag_coassociation']:.3f}`")
        for cluster_index, cluster in enumerate(clusters, start=1):
            lines.append(f"- Cluster {cluster_index}: {', '.join(cluster)}")
        lines.append("")

    lines.extend(
        [
            "## 6. 共识矩阵解读",
            "",
            "co-association 值接近 1 表示两个候选在多次 LLM 运行中反复被分到一起；接近 0 表示它们稳定地被分开；中间值表示关系不稳定或存在化学解释上的模糊性。",
            "",
            "## 7. 稳定性与局限性",
            "",
            "- 本分析评估的是 LLM 生成分区在多次运行之间的稳定性，不等价于绝对化学正确性。",
            "- 共识聚类可以降低单次 LLM 输出随机性的影响，但不能证明 cluster 是化学最优。",
            "- 候选数量很少的变量维度需要谨慎解读，因为矩阵和层次聚类对少量样本更敏感。",
            "- 如果多个 off-diagonal 值集中在 0.4 到 0.6 附近，通常表示该维度存在不稳定或化学上较模糊的分组关系。",
            "",
            "## 8. 输出文件",
            "",
        ]
    )
    for output_file in output_files:
        lines.append(f"- `{output_file}`")

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def save_order_json(path: Path, ordered_dimensions: Sequence[str]) -> None:
    path.write_text(json.dumps(list(ordered_dimensions), ensure_ascii=False, indent=2), encoding="utf-8")


def save_partition_json(path: Path, partition_payload: Mapping[str, Sequence[Sequence[str]]]) -> None:
    path.write_text(json.dumps(partition_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_run_outputs_json(
    path: Path,
    args: argparse.Namespace,
    model_names_used: Sequence[str],
    prompt_variants_used: Sequence[int],
    run_records: Sequence[Mapping[str, Any]],
) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script_configuration": {
            "input_json": str(args.input_json),
            "reaction_context_json": str(args.reaction_context_json),
            "output_dir": str(args.output_dir),
            "n_runs": args.n_runs,
            "temperature_list": args.temperature_list,
            "prompt_variant_mode": args.prompt_variant_mode,
            "candidate_order_mode": args.candidate_order_mode,
            "consensus_linkage": args.consensus_linkage,
            "target_clusters": args.target_clusters,
            "max_clusters_per_dimension": args.max_clusters_per_dimension,
            "dry_run": args.dry_run,
            "no_web_search": args.no_web_search,
            "random_seed": args.random_seed,
        },
        "model_names_used": list(model_names_used),
        "prompt_variant_indices_used": list(prompt_variants_used),
        "runs": list(run_records),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def sanitize_run_records_for_json(run_records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    sanitized: List[Dict[str, Any]] = []
    for run_record in run_records:
        copy_record = dict(run_record)
        sanitized_partitions = {}
        for dimension, partition_result in copy_record.get("partitions", {}).items():
            result_copy = dict(partition_result)
            result_copy.pop("coassociation", None)
            result_copy.pop("same_counts", None)
            sanitized_partitions[dimension] = result_copy
        copy_record["partitions"] = sanitized_partitions
        sanitized.append(copy_record)
    return sanitized


def regenerate_heatmap_from_run_outputs(run_outputs_path: Path) -> None:
    if not run_outputs_path.exists():
        raise FileNotFoundError(f"Run outputs JSON does not exist: {run_outputs_path}")
    logger.info("Loading consensus run outputs from {}", run_outputs_path)
    payload = json.loads(run_outputs_path.read_text(encoding="utf-8"))
    config = payload.get("script_configuration", {})
    if not isinstance(config, Mapping):
        raise ValueError("consensus_run_outputs.json is missing script_configuration.")

    input_path = Path(str(config["input_json"])).expanduser()
    output_dir = Path(str(config["output_dir"])).expanduser()
    heatmap_path = output_dir / CONSENSUS_HEATMAP_PNG
    data = load_input_json(input_path)
    canonical_items_by_dimension = {
        dimension: [clean_text(entry.get("common_name")) for entry in entries]
        for dimension, entries in data.items()
    }
    run_records = payload.get("runs", [])
    if not isinstance(run_records, list):
        raise ValueError("consensus_run_outputs.json field runs must be a list.")

    target_clusters = str(config.get("target_clusters", "auto"))
    max_clusters_per_dimension = int(config.get("max_clusters_per_dimension", 5))
    consensus_linkage = str(config.get("consensus_linkage", "average"))
    consensus_by_dimension: Dict[str, Dict[str, Any]] = {}

    logger.info("Reconstructing dimensions from {}", input_path)
    for dimension, items in canonical_items_by_dimension.items():
        logger.info("Dimension {} has {} items", dimension, len(items))
        result = build_consensus_partition_for_dimension(
            dimension=dimension,
            run_records=run_records,
            canonical_items=items,
            target_clusters=target_clusters,
            max_clusters_per_dimension=max_clusters_per_dimension,
            linkage=consensus_linkage,
        )
        consensus_by_dimension[dimension] = result

    ensure_output_dir(output_dir)
    dimension_paths = save_consensus_heatmap(
        heatmap_path,
        consensus_by_dimension,
        canonical_items_by_dimension,
    )
    logger.info("Regenerated combined heatmap path: {}", heatmap_path)
    for dimension_path in dimension_paths:
        logger.info("Regenerated per-dimension heatmap path: {}", dimension_path)


def main() -> None:
    args = parse_args()
    if args.heatmap_only_from_run_outputs is not None:
        regenerate_heatmap_from_run_outputs(args.heatmap_only_from_run_outputs.resolve())
        return

    if args.n_runs < 2:
        raise ValueError("--n-runs must be at least 2 for consensus analysis.")
    if args.max_clusters_per_dimension < 1:
        raise ValueError("--max-clusters-per-dimension must be at least 1.")

    input_path = args.input_json.resolve()
    reaction_context_path = args.reaction_context_json.resolve()
    output_dir = args.output_dir.resolve()
    ensure_output_dir(output_dir)

    logger.info("Loading clustering input from {}", input_path)
    logger.info("Loading reaction-level context from {}", reaction_context_path)
    data = load_input_json(input_path)
    reaction_context_data = load_reaction_context_json(reaction_context_path)
    reaction_context_summary = build_reaction_context_summary(reaction_context_data, list(data.keys()))

    client, settings = build_client()
    if not args.dry_run and client is None:
        raise RuntimeError("openai package is not installed; use --dry-run or install the OpenAI SDK.")

    temperatures = parse_temperature_list(args.temperature_list)
    run_records: List[Dict[str, Any]] = []
    model_names_used: List[str] = []
    prompt_variants_used: List[int] = []

    for run_index in range(args.n_runs):
        model_name = choose_model_for_run(run_index, args, settings)
        temperature = choose_temperature_for_run(run_index, temperatures)
        prompt_variant_index, _ = choose_prompt_variant(run_index, args.prompt_variant_mode)
        model_names_used.append(model_name)
        prompt_variants_used.append(prompt_variant_index)
        logger.info("Starting consensus attempt {}/{} with model {}", run_index + 1, args.n_runs, model_name)
        try:
            run_record = run_single_consensus_attempt(
                run_index=run_index,
                args=args,
                client=client,
                model_name=model_name,
                temperature=temperature,
                data=data,
                reaction_context_summary=reaction_context_summary,
            )
            run_records.append(run_record)
        except Exception as exc:
            logger.error("Consensus attempt {} failed: {}", run_index + 1, exc)
            if args.dry_run:
                raise
            run_records.append(
                {
                    "run_index": run_index + 1,
                    "model": model_name,
                    "temperature": temperature,
                    "prompt_variant_index": prompt_variant_index,
                    "order": None,
                    "partitions": {},
                    "errors": [{"stage": "run", "error": str(exc)}],
                    "fallback_or_repair_operations": [],
                }
            )

    successful_order_results = [
        run_record["order"]
        for run_record in run_records
        if isinstance(run_record.get("order"), Mapping)
    ]
    consensus_order, order_votes_df, order_scores = build_order_consensus(
        successful_order_results, 
        list(data.keys())
    )

    canonical_items_by_dimension = {
        dimension: [clean_text(entry.get("common_name")) for entry in entries]
        for dimension, entries in data.items()
    }
    consensus_by_dimension: Dict[str, Dict[str, Any]] = {}
    consensus_partition: Dict[str, List[List[str]]] = {}
    for dimension in data:
        result = build_consensus_partition_for_dimension(
            dimension=dimension,
            run_records=run_records,
            canonical_items=canonical_items_by_dimension[dimension],
            target_clusters=args.target_clusters,
            max_clusters_per_dimension=args.max_clusters_per_dimension,
            linkage=args.consensus_linkage,
        )
        consensus_by_dimension[dimension] = result
        consensus_partition[dimension] = result["partition"]

    order_path = output_dir / ORDER_CONSENSUS_JSON
    partition_path = output_dir / PARTITION_CONSENSUS_JSON
    matrix_csv_path = output_dir / CONSENSUS_MATRIX_CSV
    run_outputs_path = output_dir / CONSENSUS_RUN_OUTPUTS_JSON
    summary_md_path = output_dir / CONSENSUS_SUMMARY_MD
    heatmap_path = output_dir / CONSENSUS_HEATMAP_PNG
    order_votes_path = output_dir / ORDER_PAIRWISE_VOTES_CSV
    partition_summary_path = output_dir / PARTITION_SUMMARY_CSV

    ordered_partition_payload = {
        dimension: consensus_partition[dimension]
        for dimension in consensus_order
        if dimension in consensus_partition
    }
    for dimension in data:
        if dimension not in ordered_partition_payload:
            ordered_partition_payload[dimension] = consensus_partition[dimension]

    save_order_json(order_path, consensus_order)
    save_partition_json(partition_path, ordered_partition_payload)
    save_consensus_matrix_csv(matrix_csv_path, consensus_by_dimension, canonical_items_by_dimension)
    order_votes_df.to_csv(order_votes_path, index=False)
    save_partition_summary_csv(partition_summary_path, ordered_partition_payload)
    save_consensus_heatmap(heatmap_path, consensus_by_dimension, canonical_items_by_dimension)
    save_run_outputs_json(
        run_outputs_path,
        args,
        model_names_used,
        prompt_variants_used,
        sanitize_run_records_for_json(run_records),
    )
    output_files = [
        order_path,
        partition_path,
        matrix_csv_path,
        run_outputs_path,
        summary_md_path,
        heatmap_path,
        order_votes_path,
        partition_summary_path,
    ]
    write_chinese_markdown_report(
        summary_md_path,
        args,
        input_path,
        reaction_context_path,
        model_names_used,
        consensus_order,
        order_scores,
        consensus_by_dimension,
        ordered_partition_payload,
        output_files,
    )

    successful_partition_counts = {
        dimension: int(consensus_by_dimension[dimension]["n_successful_runs"])
        for dimension in consensus_by_dimension
    }
    logger.info("Consensus workflow completed successfully.")
    logger.info("Output directory: {}", output_dir)
    logger.info("Successful order runs: {}", len(successful_order_results))
    logger.info("Successful partition runs per dimension: {}", successful_partition_counts)
    logger.info("Final consensus order: {}", consensus_order)


if __name__ == "__main__":
    main()
