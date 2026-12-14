# Selective activation in a connectome-based model of the *Drosophila* brain: code and stored results

This repository holds the code and the stored results behind the paper *Selective activation in a
connectome-based model of the Drosophila brain: proven limits and explicit stimuli*
(`paper/paper.pdf`). It contains only what produces the paper's numbers and its three figures.

Files keep the relative paths they had in the project where the analyses were run, so that every
script finds its helpers as it did then. The scripts compute the repository root from their own
location (the lines that define `_REPO`); originally they named the project folder by its absolute path.

## Where each result comes from

Paths are relative to the repository root. `SP` is `notes/search-2026-12-08/sync-probe`; stored
results are under `data/fly-runs/`.

| Result in the paper | Code | Stored results and logs |
| --- | --- | --- |
| The model as simulated (Methods) | `python/tln/spiking.py` (exact integration on the 0.1 ms grid), `python/tln/compiled.py` with `_kernel.c` (the same loop in C), `python/scripts/fly_batch.py` (loads the published model) | |
| Agreement with Brian 2 (Methods) | `SP/lim_brian.py`, `SP/lim_brian_proved.py`, `SP/tb_brian.py`; `python/tests/test_spiking.py` | `SP/lim-brian-test.log`, `SP/lim-brian-proved.log` |
| Sensory neurons, output neurons, cell types | `python/scripts/fly_stimuli.py`, `python/scripts/fly_labels.py` | `stimuli_783.json`, `labels_783.json` |
| Limits: 747, 662, 377 dominated, 370; per class 114/316/455 and 79/194/273 (Table 1, Fig. 2) | `SP/lim_cert.py` (mode `first outputs`); ceilings `SP/xw_ceiling.py` | `.../limit/lim-first-outputs.json`, `.../frame/xw-ceiling.json`; `SP/lim-first-outputs.log`, `SP/xw-ceiling-*.log` |
| Certificates verified in exact rational arithmetic | `SP/lim_exact.py` | `SP/lim-exact.log`, `.../limit/lim-exact-first-outputs.json` |
| Stimulus built: 79 / 193 / 273 (Table 1) | the independent referee's code in `SP/lim-referee/` (`e_primal.py`, `j2_edge.py`, `k2_steady.py`, `k3_verify.py`, helpers `ref_*.py`), and `SP/lim_recheck.py` | logs in `SP/lim-referee/`, `SP/lim-recheck.log`; `.../limit/lim-design-outputs.json` |
| Random wiring and reduced wiring (Table 1) | `notes/manuscript-2026-12-10/controls/census.py`, `cutoff.py` | `controls/logs/null-degree.log`, `controls/logs/cut5-limits.log`, `controls/results/` |
| Single sensory volleys: 72 of 79; the address of Fig. 1 | `notes/control-polytope-2026-12-09/designs.py`, `runs.py` | `designs.json`, `designs.log`, `runs.log`, `score.log`; `control-polytope-2026-12-09/runs.json` |
| Spike trains: 154 of 194 | `SP/lim_proved_senses.py`, `SP/lim_proved_senses_exact.py` | `.../limit/lim-proved-senses*.json`; `SP/lim-proved-senses-*.log` |
| Presynaptic partners: 147 of 362, 161 after the exhaustive search, 169 without an isolating volley; 16; 34 and 70 | `SP/xa_test.py`, `SP/xa_actuators.py`; exhaustive search `controls/undecided.py` | `.../contrast/xa-test-testA.json`; `SP/xa-test-testA.log`; `controls/results/undecided.json` |
| Whole cell types: 48 of 130; DNa02 by LAL010 and VES071 | `notes/method-2026-12-09/types_test.py` | `method-2026-12-09/types-test-*.json`, `types-test-*.log` |
| LC4, LPLC2, LC9 | `notes/method-2026-12-09/circuits_check.py`, `circuits_read.py` | `circuits-check.json`, `circuits-*.log` |
| Volleys that stimulate a type another data set lists as inhibitory (Limitations) | `controls/sign_check.py`, with `notes/mechanism-2026-12-10/signs.py` | `controls/logs/sign_check.log`, `mechanism-2026-12-10/signs-contradicted.json` |
| Touch on the antenna: suppression factors, silencing, other sensory classes (Fig. 3) | `notes/mechanism-2026-12-10/stroke.py` (simulations), `percept.py`, `stroke_read.py`, `stroke_marks.py` | `mechanism-2026-12-10/stroke-*.json`, `stroke-marks-*.log` |
| Five outputs closed at 100 Hz, exact certificates, 40 matched pairs | `notes/mechanism-2026-12-10/two_every.py`, `exact_gate.py` | `two-every-F.json`, `two-every-F.log` |
| Random and designed stimuli for the five closed outputs | `notes/mechanism-2026-12-10/need_method.py` | `need-F.json`, `need-method-F.log` |
| The two other connectomes, earlier and later settings | `notes/demo-2026-12-10/xb_build.py` (builds the three brains), `notes/mechanism-search-2026-12-11/recheck_stroke.py`, `votes.py` | `mechanism-search-2026-12-11/recheck/`, `recheck-stroke-*.log`, `stroke-marks-{M,B}.log` |
| The numbers of the antenna section, recounted | `notes/manuscript-2026-12-10/antenna/recount.py` | `antenna/logs/recount.log` |
| Figures 1 to 3 | `notes/manuscript-2026-12-10/figures/fig1_concept.py`, `fig2_limits.py`, `fig3_antenna.py`, drawn from `figures/source-data/` | tables made by `figures/extract_main_figures.py`, `figures/extract_source_data.py` and `antenna/extract.py`; anatomy by `figures/extract_anatomy.py` |
| Per-neuron tables and recounts | `notes/manuscript-2026-12-10/tables/make_tables.py`, `check_sensory_volleys.py`, `check_partner_volleys.py` | the CSV files in `tables/` |

Each script's docstring gives its usage. Long runs were made through
`notes/manuscript-2026-12-10/controls/capped.sh`, which caps memory with `systemd-run` (Linux).

## Data

Included: `data/fly-runs/` holds the stored results (about 60 MB) from which the paper's numbers and
figures are recounted.

Not included, because they are public: put them in these folders.

- The published model of Shiu et al. (github.com/philshiu/Drosophila_brain_model): `Completeness_783.csv`
  and `Connectivity_783.parquet` in `data/shiu-model/` (the version 630 files only for `python/scripts/fly_reproduce.py`).
- The FlyWire annotations (github.com/flyconnectome/flywire_annotations):
  `Supplemental_file1_neuron_annotations.tsv` in `data/flywire-annotations/`.
- Only to redraw the anatomy: the FlyWire skeletons `sk_lod1_783_healed_ds2.parquet`
  (doi:10.5281/zenodo.10877326) in `data/flywire-skeletons/`.
- Only for the antenna section's other two connectomes and the sign check: release 888 of the second
  female (`banc_888_meta.feather`, `banc_888_edgelist_simple_v3.feather`) in
  `data/other-connectomes/banc/`, and release 1.0 of the male central nervous system
  (`body-annotations-male-cns-v1.0-minconf-0.5.feather`, `body-neurotransmitters-male-cns-v1.0.feather`,
  `connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather`) in
  `data/other-connectomes/malecns/v1.0/flat-connectome/`.

Not included, because they are large and derived: the three rebuilt brains
`data/fly-runs/demo-2026-12-10/brain-{F,B,M}.{npz,json}` (about 650 MB), written by
`notes/demo-2026-12-10/xb_build.py`.

## Requirements

Python 3.13 with the packages in `requirements.txt`. `python/tln/compiled.py` builds `_kernel.c` with
the system C compiler on first use and falls back to the Python loop where it cannot.

## What was checked in this repository

Run here on 2026-12-13, from the repository's own files and the public model:

- Figures 1 to 3 rebuild pixel for pixel from `figures/source-data/`.
- `figures/extract_main_figures.py` and `antenna/extract.py` regenerate those tables byte for byte.
- `antenna/recount.py` and `controls/sign_check.py` reproduce their stored logs.
- `tables/check_sensory_volleys.py` gives 72 of 72 and `tables/check_partner_volleys.py` gives 147.

The long analyses (linear programs over the whole brain and the simulations) were not rerun here;
their logs and stored results are included.

## Gaps in the record

- No script writes `controls/results/null-degree-summary.json`; it condenses
  `data/fly-runs/manuscript-controls-2026-12-11/null-degree.json`, which is included.
- The referee built the stimuli for 77, 189 and 257 neurons in memory and stored only totals; the 22
  stimuli of the second step are stored (`SP/lim-referee/j2_stimuli.json`, `k2_stimuli.json`).
- Some numbers were copied by hand from the logs: `figures/source-data/senses_attained.csv`, Table 1 of
  the paper, and "29% to 53%" (1 - 56/79 and 1 - 174/370). `method-2026-12-09/circuits-pairs.json` was
  written by hand from the literature.
- The commands of the stroke runs in FlyWire are not logged; they follow the usage line of `stroke.py`.
- `make_tables.py` and `extract_source_data.py` also read a few stored results of analyses that are not
  in the paper, for columns and tables the paper does not use; those files are included so the scripts run.
- `first_look.py` has one function that imports a module not included here; the paper's scripts do not call it.
