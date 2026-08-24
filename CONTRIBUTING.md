# Contributing

Contributions that improve reproducibility, documentation, testing, or
scientific clarity are welcome.

## Before opening a change

1. Create a focused branch from the current development branch.
2. Install the dependencies from `requirements.txt`.
3. Run `python -m pytest -q`.
4. Explain whether the change is presentational, numerical, or scientific.

## Scientific-change policy

Changes to the following require an explicit scientific rationale and
before/after numerical evidence:

- lattice or reciprocal-space conventions;
- CIF interpretation or neighbour construction;
- hopping amplitudes, cutoffs, defaults, or tolerances;
- Bloch-phase and Hamiltonian construction;
- k-path definitions or reference coordinates;
- Weyl-search, Berry-phase, or Chern-number algorithms.

Keep presentation-only refactoring separate from scientific changes. Do not
replace defaults merely to improve figures, and do not describe an exploratory
topology result as validated without independent evidence.

## Tests

Tests should target stable invariants such as dimensions, Hermiticity,
reciprocal duality, coordinate conversion, and deterministic spectra. New tests
must state their numerical tolerance. Avoid assertions that encode unvalidated
Weyl-node locations or Chern-number conclusions.

## Data and attribution

Do not add unpublished collaborator data, paper figures, correspondence, large
generated outputs, or third-party structures without permission and a clear
source. Generated results belong under the ignored `results/` or `figures/`
directories unless a small file is intentionally curated for documentation.

## Pull requests

Describe:

- the motivation and scope;
- commands used for verification;
- any numerical differences;
- data provenance and permission implications;
- known limitations.

This repository does not currently carry an open-source licence. Discuss
substantial reuse or redistribution with the author before contributing.
