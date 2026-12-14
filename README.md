# drosophila-selective-activation

Code and stored results for "Selective activation in a connectome-based model of the Drosophila
brain: proven limits and explicit stimuli" (`paper/paper.pdf`).

## Setup

Python 3.13, then `pip install -r requirements.txt`.

Public data goes in `data/` (not included):

- `data/shiu-model/`: `Completeness_783.csv`, `Connectivity_783.parquet` from
  https://github.com/philshiu/Drosophila_brain_model
- `data/flywire-annotations/`: `Supplemental_file1_neuron_annotations.tsv` from
  https://github.com/flyconnectome/flywire_annotations
- `data/flywire-skeletons/`: `sk_lod1_783_healed_ds2.parquet` (doi:10.5281/zenodo.10877326), only
  needed to redraw the anatomy
- `data/other-connectomes/banc/` and `data/other-connectomes/malecns/v1.0/flat-connectome/`: BANC 888
  and male CNS v1.0, only needed for the antenna comparison and the sign check

`data/fly-runs/` has the stored results the paper's numbers come from.

## Layout

- `python/`: the simulator (`tln/spiking.py`, `tln/compiled.py`) and the scripts that load the model
- `notes/search-2026-12-08/sync-probe/`: limits and certificates (`lim_cert.py`, `lim_exact.py`,
  `xw_ceiling.py`), spike trains (`lim_proved_senses.py`), partner volleys (`xa_test.py`);
  `lim-referee/` builds the stimuli that reach the limits
- `notes/control-polytope-2026-12-09/`: single sensory volleys
- `notes/method-2026-12-09/`: cell-type volleys and the LC4/LPLC2/LC9 comparison
- `notes/mechanism-2026-12-10/`, `notes/mechanism-search-2026-12-11/`, `notes/demo-2026-12-10/`:
  the antenna analysis and the other two connectomes
- `notes/manuscript-2026-12-10/`: figures, per-neuron tables, controls, and recounts

Usage is in each script's docstring.

## Figures

```
cd notes/manuscript-2026-12-10/figures
python fig1_concept.py
python fig2_limits.py
python fig3_antenna.py
```

## Notes

- Table 1 and `figures/source-data/senses_attained.csv` were copied from the logs by hand.
- The stimuli behind the "stimulus built" counts were only logged as totals, except the 22 in
  `lim-referee/j2_stimuli.json` and `k2_stimuli.json`.
- The three rebuilt brains (`data/fly-runs/demo-2026-12-10/`, about 650 MB) are not included;
  `notes/demo-2026-12-10/xb_build.py` makes them.
