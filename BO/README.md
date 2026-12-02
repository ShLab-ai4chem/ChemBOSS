# BO examples

The public BO entry points in this directory are:

- `run_dryexp.py`: dry-experiment reproduction and module/partition ablations.
- `run_realexp_example_proj_round_0.py`: wet-experiment round-0 diversity sampling.
- `run_realexp_example_proj_round_n.py`: wet-experiment BO using prior wet-lab results and fine-tuned LLM predictions.

The modules under `data/`, `mcts/`, `sampler/`, `type/`, `cluster/`, and
`utils/` are runtime dependencies and must remain with the entry points.

## Dry experiments

From the repository root, run:

```bash
bash BO/run_dryexp.sh
```

The default command runs the Suzuki full model for 40 BO rounds with
`SFT_1.0`, the expert partition, `kappa=0.01`, and 20 independent seeds:
`100, 200, ..., 2000`. Raw results are written under:

```text
Data/03-bo/Suzuki/dryexp_reproduction/0.01/full/expert/SFT_1.0/
```

For a short smoke test, override the seeds and rounds without editing code:

```bash
bash BO/run_dryexp.sh --seeds 100 --iteration 2 --job_name dryexp_smoke
```

Other datasets and ablations can be selected through the same script:

```bash
DATASET_NAME='buchwald_Cc1ccc(Nc2cccnc2)cc1' \
PSEUDO_METHOD=SFT_2.0 \
PARTITION_METHOD=expert \
ACTIVATED_MODULE=wo_both \
KAPPA=0.01 \
bash BO/run_dryexp.sh --seeds 100
```

Valid dataset, partition, pseudo-data, and ablation names are listed by:

```bash
python BO/run_dryexp.py --help
```

## Wet-experiment deployment examples

The `example_proj` files contain the inputs and expected output locations used
by the wet-lab workflow.

Round 0 uses diversity-aware random sampling before any wet-lab result exists:

```bash
python BO/run_realexp_example_proj_round_0.py
```

Output:

```text
Data/03-bo/example_proj/round_0/ChemBOSS_design_k1.0.csv
```

Round `n` uses previous wet-lab results, pending-experiment masks, and
fine-tuned LLM predictions:

```bash
python BO/run_realexp_example_proj_round_n.py
```

Outputs include the recommendations for `kappa = 1.0, 2.0, 4.0, 8.0` under:

```text
Data/03-bo/example_proj/round_n/
```
