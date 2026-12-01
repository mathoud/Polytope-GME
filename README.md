# Polytope Measure of Genuine Multipartite Entanglement — code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24725831.svg)](https://doi.org/10.5281/zenodo.24725831)

`reproduce_numerics.py` is the code for M. Gharahi, *Polytope Measure of Genuine Multipartite Entanglement* (2026). This one script reproduces every numerical value, table and data figure in the paper.

## Requirements

- Python 3.10 or later (the script uses `int.bit_count`)
- NumPy, SciPy (`scipy.spatial.ConvexHull`), and Matplotlib

The script was tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.

## Usage

```
python3 reproduce_numerics.py --samples 10000   # everything, about 10 s
python3 reproduce_numerics.py --examples-only   # named-state checks only, about 1 s
```

The script prints each check next to the value printed in the paper. It stops with an `AssertionError` if any check fails.

## What it reproduces

| Part of the paper | Function |
|---|---|
| Bipartite measure $\mathcal{G}_2=2\sqrt2\,S(\rho_1)$ | `bipartite` |
| Tripartite formula, Heron identity, GHZ$_3$ hexagon | `three_qubits` |
| Three-qubit comparison table: GHZ$_3$, $\psi_1,\dots,\psi_4$ ($s_i$, $\min_i\mathcal{C}_i^2$, $F_{123}$, $\widehat{\mathcal{G}}_3$) | `three_qubits` |
| Four-qubit table: HS$_4$, Cl$_4$, GHZ$_4$, W$_4$, two Bell pairs (cut entropies and $\mathcal{G}_4^3$) | `four_qubits` |
| Four-qubit maximum and $\widehat{\mathcal{G}}_4(\mathrm{HS}_4)\approx0.9989$ | `four_qubits` |
| Independent blocks: dimensions $n-r$, square, hexagon, segment, point | `independent_blocks` |
| Entanglement networks: the two four-party Bell networks ($\mathcal{G}_4^3=128,160$); spanning-tree sum $=\det L^{(r)}$; random weighted graphs on 4 and 5 parties | `networks` |
| GHZ$_n$ volumes, $n=2,\dots,6$ | `ghz_family`, `verify_named_cases` |
| W-state filtering: table for $n=3,4,5$ and the figure of the whole family | `locc_experiment`, `figures` |
| Haar-random states, 3 and 4 qubits: table, figure, closed formula vs. convex hull | `random_experiment`, `figures` |

## Output files

All output files are written beside the script.

- `numerical_results.json`: all checks and summary statistics, with software versions and tolerances. With `--examples-only`, `paper_examples.json` is written instead.
- `haar_3qubits.csv`, `haar_4qubits.csv`: per-sample volume, $\mathcal{G}_n$, $\widehat{\mathcal{G}}_n$ and all cut entropies.
- `haar_states_3qubits.npz`, `haar_states_4qubits.npz`: the sampled state vectors and their seeds.
- `locc_W3_curve.csv`, `locc_W4_curve.csv`, `locc_W5_curve.csv`, `locc_W_examples.csv`: the W-state filtering data.
- `haar_polytope_distributions.pdf/.png`, `locc_W_family.pdf/.png`: the two data figures of the paper.

The JSON output also lists the greedy vertices of the named three- and four-qubit polytopes that are drawn in the paper's figures.

## Conventions

- Party 1 is the most significant computational-basis bit. Bit $i$ of a cut mask labels party $i+1$.
- Entropies are in bits. Volumes use the Euclidean metric induced on the zero-sum subspace $\mathcal{L}_n$.
- Haar states use NumPy's PCG64 generator with seed $20261114+n$, i.e. 20261117 for three qubits and 20261118 for four. The random graphs use seed 20261129.
- Numerical tolerances:
  - density-matrix eigenvalues at or below $10^{-14}$ are discarded;
  - duplicate vertices are identified after rounding to 12 decimal places;
  - rank uses an absolute singular-value threshold of $10^{-10}$.

  These tolerances belong to the numerical implementation only. The analytic construction is exact.

## Method

The script computes the entropy of every nontrivial bipartition and forms the $n!$ greedy vertices $v^\pi_{\pi(k)}=\mathcal{E}(I_k^\pi)-\mathcal{E}(I_{k-1}^\pi)$. It then takes the volume of their convex hull in an orthonormal basis of $\mathcal{L}_n$. For three and four parties, it also evaluates the closed formulas and checks that the two results agree.

## Acknowledgments

This script was developed with the assistance of GPT-6.1 Sol (OpenAI) and independently verified by the author, Masoud Gharahi.

## License

Released under the MIT License.
