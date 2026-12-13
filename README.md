# Timing Photon Detection to Reveal Hidden Dissipation

Code and numerical data by Yanhong Lu. This repository studies how the timing of photon detections affects the visibility of a steady current in a fluctuating molecular barrier. It contains six numerical calculations and the source for both figures.

## Reproduce the figures

From the repository root, use Python 3.11 and the tested package versions:

```sh
python -m pip install -r requirements.txt
python src/figures.py
```

The plotter uses saved numerical results and writes editable SVG and PDF figures to `article/figures/`. The figure inputs are `results/spacing_full.json` (Fig. 1) and `results/local_information_full.json` (Fig. 2).

The five optical settings in [the calibration table](data/chung_table1.csv) are central estimates from [Chung et al., Chem. Phys. 422, 229 (2013), Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3892999/). See [data provenance](data/README.md). The driven cycles and acquisition schedules are theoretical. Times are expressed in units of the kinetic time scale.

## Recompute the data

Each calculation takes `smoke` for a small check or `full` for the published numerical grid. The two modes write separate files in `results/`. Running `full` replaces the corresponding saved result. Floating-point residuals can vary across platforms.

Run `python src/crossover.py smoke` and then `python src/crossover.py full` for the matched reversible fits, finite-record error bounds, and six-gate comparison. `bounds` in these files are the exponential rates entering the upper and lower risk inequalities in Section S10. Each occupancy mask of a given cardinality is included once.

Run `python src/local_information.py smoke` and then `python src/local_information.py full` for the likelihood derivatives and Fig. 2. `curves` contains the sums of triple and quartet Fisher information and the nonempty probability at equal contribution. `geometry` contains the two sixteen-gate schedules and their conditional information. The ratio bound uses the central quartet in the plus schedule and the complete minus schedule. These comparisons concern independent records in the local limit, with one retained photon in each occupied gate. `contrast` halves the probability difference around 0.5 as a scaling check. Gate occupancy 1/2 corresponds to a mean dose of log(2) photons per gate.

Run `python src/mirror_match.py smoke` and then `python src/mirror_match.py full` to verify the exact ambiguity of a reflected quartet in Section S12. The output records the derivative, rotation angle, largest probability residual, and the reversal distance for the alternative timing.

Run `python src/spacing.py smoke` and then `python src/spacing.py full` to generate the reversal signal at 71 by 71 lag pairs and the information along the fixed-duration cut in Fig. 1. Rows correspond to the last gap and columns to the first. The fixed middle gap is one kinetic time unit. The five information curves condition on four occupied gates. `local` contains the small shifts, the information ratio when halving the shift, and the efficiency of unweighted parity relative to the score in Section S13.

For the network calculation run `python src/near_equilibrium.py smoke` and then `python src/near_equilibrium.py full`. The full set uses seed 122603. It stores the squared reversal norm divided by entropy production, the linear limit for each current direction, the entropy production, and the errors of the reversible match. The perturbation amplitudes test convergence of derivatives.

For the optical calculation run `python src/photon_transfer.py smoke` and then `python src/photon_transfer.py full`. Each entry uses exact finite-state matrix propagation in floating-point arithmetic. The checks include time-symmetric gaps, zero drive, both current orientations, the parity identity, and a comparison of the signed lag multisets of two 36-gate schedules. The schedule uses the union of a quartet with gaps (0.2, 0.3, 1) and its mirror. The spacing parameter is 5 in kinetic units. This check illustrates the geometry of the gates. The asymptotic detection bounds are analytic.

## Reuse

The software is available under the [MIT License](LICENSE). The author's original numerical results are available under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the original study for the optical measurements. The licenses here cover the author's contributions.
