# DeepSPIR

DeepSPIR predicts S-RNase–SLF recognition specificity from protein sequences and prioritizes candidate residues for experimental follow-up. This repository contains the software, curated pair identifiers, fixed five-fold splits and configuration files. Trained checkpoints, feature caches, numerical source data and molecular-simulation outputs are provided separately in the companion [Zenodo data archive](https://doi.org/10.5281/zenodo.24137354).

## Installation

Clone the [DeepSPIR GitHub repository](https://github.com/herherw/DeepSPIR) and enter its root directory.

```bash
git clone https://github.com/herherw/DeepSPIR.git
cd DeepSPIR
```

Use Python 3.12 to match the reported environment, then install DeepSPIR and its required dependencies.

```bash
python --version
python -m pip install .
```

Install the optional ESM-C dependency only when predicting previously unseen sequences.

```bash
python -m pip install ".[esmc]"
```

## Running DeepSPIR

1. To run the released `PhS3_PhS9-SLF1` example, download `inputs_and_features.tar.gz` and `checkpoints_case.tar.gz` from the companion [Zenodo data archive](https://doi.org/10.5281/zenodo.24137354). Place both archives in the repository root and extract them.

```bash
tar -xzf inputs_and_features.tar.gz
tar -xzf checkpoints_case.tar.gz
```

   Keep the paths stored in the archives. After extraction, `data/examples/protein1.fasta`, `data/examples/protein2.fasta`, `artifacts/features/` and `artifacts/checkpoints/case/` should exist. Run the example from the repository root.

```bash
python -m deepspir.case \
  --config configs/case.yml \
  --checkpoint artifacts/checkpoints/case/fold_1_epoch_45_model.pkl \
  --output prediction_results/example
```

   The released example uses cached features and does not require loading the upstream ESM-C model.

2. To prepare residue-aligned ESM-C and CKSAAP-ESMC caches, place the raw ESM-C embedding dictionaries at the paths specified by the configuration and run

```bash
deepspir-prepare-esmc-features --config configs/benchmark.yml
```

   Use `--audit-only` to validate inputs without writing files or `--overwrite` to replace existing caches. This command processes raw ESM-C embeddings; it does not generate them with ESM-C.

3. To train DeepSPIR on the released curated pairs, first verify the pair labels and saved five-fold assignments.

```bash
deepspir-train --config configs/benchmark.yml --validate-only
```

   This validation checks the pair table and fold assignments without starting model training. It does not load every feature cache. Start the fixed five-fold benchmark with

```bash
deepspir-train --config configs/benchmark.yml
```

   DeepSPIR trains one model for each saved outer fold. It uses `cuda:0` when available and otherwise uses the CPU. Pass `--device` to override this choice.

## Predicting additional pairs

`deepspir-predict` supports cached identifiers, supplied sequences, batch files and Cartesian products of two FASTA files. Run `deepspir-predict --help` for the available options.

## Citation and license

Use [CITATION.cff](CITATION.cff) for software citation. When using the checkpoints or source data, also cite the companion data archive at [doi:10.5281/zenodo.24137354](https://doi.org/10.5281/zenodo.24137354). The original software is licensed under [Apache-2.0](LICENSE). Dataset, feature and third-party redistribution rights are discussed in [docs/artifact_rights.md](docs/artifact_rights.md); the software license does not automatically cover those artifacts.
