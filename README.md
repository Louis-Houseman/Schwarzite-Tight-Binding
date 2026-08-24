# Schwarzite Tight-Binding and Topological Band-Structure Modelling

Python research code for constructing crystallography-derived tight-binding
models of an 84-site carbon schwarzite cell, calculating electronic band
structures, and representing reciprocal-space paths in the true first
Brillouin zone. The repository also contains exploratory numerical tools for
Weyl-candidate searches and Berry-phase/Chern-number diagnostics. These
topology routines are under validation and are not presented as definitive
evidence that this tight-binding model reproduces Weyl nodes.

| Workflow | Status |
| --- | --- |
| Band-structure pipeline | Implemented and covered by numerical checks |
| First Brillouin-zone and k-path visualisation | Implemented |
| Externally supplied reference Weyl-point visualisation | Implemented |
| Automated Weyl-candidate search | Experimental |
| Berry-phase and Chern-number diagnostics | Experimental / under validation |
| Integrated DFT or Wannier comparison | Not currently bundled |

![Tight-binding bands along the configured reciprocal-space path](docs/images/band_structure.png)

## Research motivation

Schwarzites are negatively curved, periodic carbon networks whose geometry can
produce electronic structures that differ substantially from planar carbon
allotropes. This project connects an atomistic structure in Crystallographic
Information File (CIF) format to finite-range Bloch Hamiltonians. It provides
a reproducible environment for studying how coupling choices affect the band
spectrum and for developing reciprocal-space diagnostics that can later be
compared with independently generated DFT or Wannier calculations.

The repository does **not** include DFT/Wannier input files, reference band
tables, or an automated validation pipeline. Such comparisons must therefore
be performed externally and should not be inferred from the figures here.

## Current capabilities

- Load the relaxed AFY schwarzite structure with ASE and report its cell
  geometry, composition, and periodic boundary conditions.
- Construct several spinless tight-binding coupling models, including nearest
  neighbour, additional manually selected hoppings, distance-shell models,
  boundary-only shell models, and a four-shell decay model.
- Optionally construct the existing spinful bond-SOC model.
- Build an 84 × 84 spinless Bloch Hamiltonian using full Cartesian bond vectors
  in the phase factors. The optional spinful model has dimension 168 × 168.
- Calculate bands on the configured
  `Y → Γ → Z → W₁ → W₂ → W₃ → W₄` path.
- Construct and render the true first Brillouin zone as the reciprocal-lattice
  Wigner–Seitz cell, together with the primitive reciprocal cell and k-path.
- Mark four externally supplied reference coordinates (`W₁`–`W₄`) in
  reciprocal space and on the configured path.
- Run exploratory grid searches, local refinements, sphere-charge calculations,
  dispersion cuts, and Chern-slice diagnostics.
- Save numerical arrays, text diagnostics, static PNG figures, and optional
  interactive Plotly HTML figures in mode-specific output directories.

![84-site structure preview from the distributed CIF](docs/images/structure_preview.png)

## Repository structure

```text
.
├── schwarzite_render.py          # Interactive scientific workflow
├── data/
│   └── cif/
│       └── AFY_nozeolite_relaxed.cif
├── docs/
│   └── images/                   # Selected lightweight example figures
├── tests/                        # Stable, non-topological validation checks
├── requirements.txt
├── CONTRIBUTING.md
├── CITATION.cff
└── results/                      # Generated locally; ignored by Git
```

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/Louis-Houseman/Schwarzite-Tight-Binding.git
cd Schwarzite-Tight-Binding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Quick start

The main program uses a documented interactive menu rather than command-line
flags. Run it from the repository root:

```bash
python schwarzite_render.py
```

Press Enter at each prompt for the default spinless nearest-neighbour
band-structure workflow:

1. Continue to tight binding.
2. Select the nearest-neighbour model.
3. Leave spin-orbit coupling disabled.
4. Select band structure.

The CIF path is resolved relative to `schwarzite_render.py`, while generated
files are written relative to the current working directory.

## Example workflows

### Default nearest-neighbour bands

Run `python schwarzite_render.py` and choose:

```text
Start: 1
Model: 1
SOC: n
Task: 1
```

This produces the real-space Hamiltonian diagnostics, the configured band
structure, a Fermi-level zoom, structure renderings, and Brillouin-zone/k-path
figures under `results/NN/`.

### Brillouin-zone geometry only

Run the same command and choose `0` at the first prompt. The program writes the
true first-BZ and reciprocal-basis visualisation under `figures/` and exits
without constructing a tight-binding model.

![True first Brillouin zone with reciprocal-space path and reference markers](docs/images/brillouin_zone_kpath.png)

### Alternative coupling or SOC model

Choose model `2`–`7` from the model menu. Enable SOC only when the spinful
workflow is intended; the default coupling and SOC values remain defined near
the top of `schwarzite_render.py`. Each selection writes to a separate
`results/<MODE>/` directory.

### Experimental topology tasks

Tasks `2`–`5` expose the existing Weyl-candidate scan, sphere validation,
linear-dispersion cuts, and rigorous verification workflow. These calculations
can be resolution-sensitive and should be treated as research diagnostics, not
as validated scientific conclusions. Some tasks consume candidate files
created by earlier tasks.

## Generated outputs

The default workflow creates:

```text
results/NN/
├── data/
│   ├── H_cut1.70.npy
│   └── eigs_cut1.70.npy
└── figures/
    ├── bands_cut1.70.png
    ├── bands_zoom_cut1.70_N8.png
    ├── bz_wireframe_basis.png
    ├── kpath_reciprocal.png
    ├── structure_preview.png
    └── *.html
```

Topology tasks additionally write candidate tables, Chern summaries, Berry-flux
figures, sphere-validation reports, and verification JSON files. `results/`,
`figures/`, and generated HTML are ignored by Git. Only selected presentation
images are retained in `docs/images/`.

## Scientific conventions

### Structure and Hamiltonian

`data/cif/AFY_nozeolite_relaxed.cif` contains the 84-carbon periodic cell used
by the model. Its current header records conversion by Open Babel 2.3.2 but
does not document the upstream structure database, relaxation calculation, or
literature DOI. That provenance should be supplied in any formal publication.

ASE generates periodic neighbour lists. For each undirected hopping, the Bloch
Hamiltonian uses

```text
Hᵢⱼ(k) = -tᵢⱼ exp(i k · dᵢⱼ)
```

where `dᵢⱼ = rⱼ - rᵢ + R` is the full Cartesian bond vector in ångström. The
default spinless Hamiltonian has one orbital per site, uniform zero onsite
energy, and hopping amplitudes defined by the selected model.

### Reciprocal coordinates

Real-space lattice vectors and reciprocal lattice vectors are stored as rows.
The reciprocal matrix is

```text
B = 2π (A⁻¹)ᵀ,
```

so `aᵢ · bⱼ = 2π δᵢⱼ`. Fractional reciprocal coordinates `f` are converted to
Cartesian inverse-ångström coordinates with `k = f @ B`. Bloch phases use
Cartesian `k`; plotting and path definitions commonly use fractional
coordinates.

The configured path combines conventional labels (`Y`, `Γ`, `Z`) with the
externally supplied reference points `W₁`–`W₄`. The reference coordinates are
visualisation and comparison inputs. They were not discovered independently by
the automated search in this repository and do not, by themselves, establish
Weyl crossings in the present model.

## Scientific status and limitations

- The code is a research framework, not a general electronic-structure package.
- Model parameters are phenomenological tight-binding quantities; energies are
  reported in the corresponding hopping-energy units unless stated otherwise.
- The selected path samples a one-dimensional route through reciprocal space;
  absence or presence of a crossing on that path is not a global proof.
- The Weyl-search pipeline is exploratory and may depend on grid resolution,
  candidate thresholds, local minimisation, band selection, and sphere radius.
- Berry and Chern calculations are implemented but remain under validation.
  Their outputs are diagnostics rather than accepted topological invariants.
- Reference coordinates come from external analysis. Outputs calculated by
  this code are clearly separated from those supplied coordinates.
- No DFT or Wannier datasets are distributed, so no direct quantitative
  agreement is claimed.

## Reproducibility and validation

The numerical defaults and scientific algorithms are kept in
`schwarzite_render.py`. Generated files are isolated by model selection.
Non-controversial invariants are checked with:

```bash
python -m pip install pytest
python -m pytest -q
```

The tests cover CIF loading, model dimensions, Hermiticity, reciprocal-lattice
duality, coordinate conversion, first-BZ folding, reciprocal periodicity, and
selected baseline eigenvalues. Numerical tolerances are stated in the tests.
They do not assert Weyl nodes or Chern-number conclusions.

## Dependencies

- [NumPy](https://numpy.org/) — arrays and eigensolvers
- [SciPy](https://scipy.org/) — geometry and numerical optimisation
- [Matplotlib](https://matplotlib.org/) — static figures
- [ASE](https://wiki.fysik.dtu.dk/ase/) — CIF and periodic-neighbour handling
- [Plotly](https://plotly.com/python/) — interactive 3D visualisation

Minimum versions are listed in `requirements.txt`. Exact floating-point output
can vary slightly with operating system, BLAS/LAPACK implementation, and
dependency version.

## Citation and acknowledgements

If this software supports published work, cite the repository using
`CITATION.cff` and cite the scientific source of the CIF, reference Weyl
coordinates, and any DFT/Wannier data separately. A formal software DOI and
upstream structure citation have not yet been assigned.

The reference coordinates are external inputs currently attributed in the code
to Bo. They should not be described as model-discovered coordinates.

## Author

Developed by **Louis Houseman** in the context of research at the
**University of Bristol**.

## Licence

No open-source licence has yet been selected. Copyright and redistribution
terms therefore remain reserved until ownership and University/collaborator
permissions are confirmed.
