# ChemBOSS

ChemBOSS is a research codebase for chemical-reaction condition optimization. It
combines reaction-space preparation, LLM-assisted variable ordering and
partitioning, a fine-tuned regression model for pseudo-label generation, and
MCTS-based Bayesian optimization for dry- and wet-experiment recommendation.

This repository is organized as a public, reproducible release. The main
workflows are:

- dry-experiment BO evaluation and module/partition ablations;
- LLM regression training and inference for pseudo-yield prediction;
- partition construction for LLM, random, and RDKit baselines;
- wet-experiment round-0 and round-N recommendation examples.

## Repository layout

```text
.
├── Basic/                     # Search-space generation and preprocessing
├── Partition/                 # LLM partition and baseline partition tools
├── Regression/                # SFT data generation, training, and inference
├── BO/                        # Dry and wet BO entry points and algorithm modules
├── Data/
│   ├── 00-basic/              # Project metadata and search spaces
│   ├── 01-cluster/            # Ordering and partition inputs used by BO
│   ├── 02-regression/         # SFT datasets and pseudo-label predictions
│   └── 03-bo/                 # BO configurations and generated recommendations
├── chemboss.yml               # Conda environment specification
└── README.md
```

## Environment

Create and activate the Conda environment from the repository root:

```bash
conda env create -f chemboss.yml
conda activate chemboss
```

`chemboss.yml` contains the Python, PyTorch, Transformers, DeepSpeed, BoTorch,
RDKit, and analysis dependencies used by the released workflows. GPU versions
of PyTorch/CUDA may need to be selected again for the target driver.

The SFT example also expects an available DeepSpeed executable:

```bash
deepspeed --help
```

## Public base model

The base model used by the SFT examples is hosted on Hugging Face:

<https://huggingface.co/AI4Chem/ChemBOMAS-basemodel>

The remote model identifier intentionally retains the historical
`ChemBOMAS-basemodel` slug because it is an external artifact name. Unless that
Hugging Face repository is renamed, changing the identifier in code will make
model loading fail. Local snapshot paths can be supplied through:

```bash
BASE_MODEL_PATH=/path/to/ChemBOMAS-basemodel \
bash Regression/sft_train_example_proj.sh
```

Set `HF_HOME` to choose a persistent Hugging Face cache directory.

## Data included in the release

The retained benchmark datasets are:

- `Suzuki`
- `buchwald_CCc1ccc(Nc2ccc(C)cc2)cc1`
- `buchwald_COc1ccc(Nc2ccc(C)cc2)cc1`
- `buchwald_Cc1ccc(Nc2ccc(C(F)(F)F)cc2)cc1`
- `buchwald_Cc1ccc(Nc2ccccn2)cc1`
- `buchwald_Cc1ccc(Nc2cccnc2)cc1`
- `example_proj`

`Data/00-basic` contains the search spaces and metadata needed to construct BO
problems. `Data/01-cluster` contains only order/partition files referenced by
`BO/run_dryexp.py`. `Data/02-regression` contains only the pseudo-label files
referenced by `PSEUDO_METHOD_MAP` plus the complete `example_proj` input.

`Data/03-bo` retains the experiment configuration references and configuration
directory trees for:

```text
Data/03-bo/
├── ablation_experiment/
├── partition_method/
└── pseudo_point/
```

The release includes the 420 Suzuki formal BO trajectories used for the current
results: 80 trajectories for the four ablation configurations and 340
trajectories for the 17 partition-method configurations. Each trajectory uses
one of the 20 fixed seeds and records 40 BO rounds. Other experiment trees keep
their configuration references but do not include raw trajectory files.

Additional experiments can be reproduced by running the corresponding
configuration with `BO/run_dryexp.py`; each seed writes a raw trajectory under
the selected output directory.

## Reproducing dry BO evaluation

The canonical dry-experiment entry point is `BO/run_dryexp.py`. Its defaults
run Suzuki for 40 BO rounds with 20 independent seeds (`100, 200, ..., 2000`),
using the expert partition, `SFT_1.0` pseudo-labels, the full ChemBOSS model,
and `kappa=0.01`:

```bash
bash BO/run_dryexp.sh
```

Outputs are written below:

```text
Data/03-bo/Suzuki/dryexp_reproduction/0.01/full/expert/SFT_1.0/
```

For a quick installation check, reduce the seed and round count:

```bash
bash BO/run_dryexp.sh \
  --seeds 100 \
  --iteration 2 \
  --job_name dryexp_smoke
```

Other datasets, ablations, partitions, and pseudo-label settings can be set
without editing the main script:

```bash
DATASET_NAME='buchwald_Cc1ccc(Nc2cccnc2)cc1' \
PSEUDO_METHOD=SFT_1.0 \
PARTITION_METHOD=expert \
ACTIVATED_MODULE=wo_both \
KAPPA=0.01 \
ITERATION=40 \
bash BO/run_dryexp.sh
```

Available names are printed by:

```bash
python BO/run_dryexp.py --help
```

### Case: reproduce the Suzuki ablation trajectories

The retained ablation experiment contains four ChemBOSS module configurations:
`full`, `wo_both`, `wo_data`, and `wo_knowledge`. Each command below uses the
default 20 seeds and 40 BO rounds and writes trajectories directly into the
corresponding retained experiment directory:

```bash
for module in full wo_both wo_data wo_knowledge; do
  python BO/run_dryexp.py \
    --dataset_name Suzuki \
    --activated_module "$module" \
    --partition_method expert \
    --pseudo_method SFT_1.0 \
    --kappa 0.01 \
    --output_dir "Data/03-bo/ablation_experiment/Suzuki/$module/0.01/expert/SFT_1.0"
done
```

This produces four leaf directories and 80 seed-level trajectory files in
total. Each seed is trained and evaluated for 40 BO iterations.

### Case: reproduce the Suzuki partition-method trajectories

The retained partition-method experiment uses `wo_data` and `SFT_0.5`. At
`kappa=0.01`, run the partition methods recorded in
`Data/03-bo/partition_method/Suzuki/bo_metric_config_reference.json`:

```bash
for partition in \
  expert \
  llm_consensus_1 llm_consensus_2 llm_consensus_4 llm_consensus_5 \
  random_auto_clusters_1 random_auto_clusters_2 random_auto_clusters_3 \
  random_auto_clusters_4 random_auto_clusters_5 \
  rdkit_auto_clusters \
  single_fixed_llm_1 single_fixed_llm_2 single_fixed_llm_3 \
  single_fixed_llm_4 single_fixed_llm_5
do
  python BO/run_dryexp.py \
    --dataset_name Suzuki \
    --activated_module wo_data \
    --partition_method "$partition" \
    --pseudo_method SFT_0.5 \
    --kappa 0.01 \
    --output_dir "Data/03-bo/partition_method/Suzuki/wo_data/0.01/$partition/SFT_0.5"
done
```

The additional `llm_consensus_3` trajectory was run at `kappa=0.1`:

```bash
python BO/run_dryexp.py \
  --dataset_name Suzuki \
  --activated_module wo_data \
  --partition_method llm_consensus_3 \
  --pseudo_method SFT_0.5 \
  --kappa 0.1 \
  --output_dir "Data/03-bo/partition_method/Suzuki/wo_data/0.1/llm_consensus_3/SFT_0.5"
```

The partition-method case contains 17 leaf configurations and 340 seed-level
trajectory files. Together with the ablation case, a complete reproduction
requires 420 independent trajectories.

For a cluster run, all 21 leaves can be executed sequentially in one GPU job
with a single seed:

```bash
SEEDS="100 200 300 400 500 600 700 800 900 1000 \
1100 1200 1300 1400 1500 1600 1700 1800 1900 2000" \
ITERATION=40 \
bash BO/reproduce_suzuki_formal_trajectories.sh
```

The same entry script can be passed to the site-specific GPU queue wrapper; one
job is sufficient for the complete 21-leaf seed-100 reproduction.

For a fast command check, append `--seeds 100 --iteration 2` to any command
above and use a temporary `--output_dir`; do not write smoke-test results into
the retained experiment directories.

The release includes the experimental runner and raw-result generation code.
Post-processing scripts used for aggregate metric tables and paper figures are
not part of this public code subset.

## LLM regression workflow

The public regression workflow is:

1. Generate SFT data from a project/search-space table.
2. Fine-tune the public base model with LoRA.
3. Run inference to produce `LLM_predict.pt` for BO initialization.

Generate inference-space data:

```bash
python Regression/make_sft_data.py \
  --project example_proj \
  --round searchspace
```

Generate training data for a wet-experiment round:

```bash
python Regression/make_sft_data.py \
  --project example_proj \
  --round round_n
```

Train and infer with the example project configuration:

```bash
bash Regression/sft_train_example_proj.sh
bash Regression/sft_inference_example_proj.sh
```

The scripts can be overridden through environment variables:

```bash
PROJECT_NAME=example_proj \
ROUND_NAME=round_n \
GPUS=1 \
bash Regression/sft_train_example_proj.sh
```

The train script writes LoRA/predictor outputs under
`Data/02-regression/<project>/<round>/saved_lora/`; inference writes
`LLM_predict.pt` and `LLM_predict.csv` into the corresponding round directory.

## Wet-experiment recommendation examples

Round 0 uses diversity-aware random sampling:

```bash
python BO/run_realexp_example_proj_round_0.py
```

Round N uses prior wet-lab results, pending experiments, fine-tuned
pseudo-labels, and BO acquisition values:

```bash
python BO/run_realexp_example_proj_round_n.py
```

Outputs are written under:

```text
Data/03-bo/example_proj/round_0/
Data/03-bo/example_proj/round_n/
```

## Partition tools

`Partition/` contains the public partition entry points:

- `variable_category_cluster_via_llm_api.py`: LLM-based ordering and clustering;
- `run_llm_consensus.bash`: API-backed consensus runs;
- `extract_single_llm_runs.py`: extract individual runs from consensus output;
- `build_baseline_partitions.py`: deterministic random and RDKit baseline partitions.

Baseline partition generation can be inspected with:

```bash
python Partition/build_baseline_partitions.py --help
```

LLM-backed partition generation requires an API configuration and may incur
remote API cost. Frozen partition files included under `Data/01-cluster/` are
sufficient for BO evaluation and do not require API calls.

## Reproducibility notes

- Use the repository root as the working directory unless a script documents
  otherwise.
- Preserve the seed list and round count when comparing with reported BO
  statistics.
- Do not compare BO methods using different pseudo-label files or partitions.
- Keep generated results in a new `job_name` directory so reruns do not
  overwrite one another.
- The public base-model identifier is an external Hugging Face name and is the
  only historical `ChemBOMAS` spelling intentionally retained.
