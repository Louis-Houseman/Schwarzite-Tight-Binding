# Schwarzite tight-binding

Interactive Python workflow for a cutoff-based tight-binding model on the
relaxed **AFY schwarzite** cell (84 carbon sites). It builds finite-range
Bloch Hamiltonians \(H(k)\), folds them into the **true first Brillouin zone**,
and plots bands along a configured reciprocal-space path. Optional spin-orbit
and Weyl/Chern diagnostics are in the same CLI; treat those as exploratory.

<p align="center">
  <img src="docs/images/band_structure.png" width="720" alt="Tight-binding bands along the configured k-path">
</p>

## Quick start

```bash
git clone https://github.com/Louis-Houseman/Schwarzite-Tight-Binding.git
cd Schwarzite-Tight-Binding
python -m venv .venv
```

Windows: `.venv\Scripts\activate`  
macOS / Linux: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
python schwarzite_render.py
```

Run from the **repository root**. The CIF is resolved next to `schwarzite_render.py`;
figures and arrays are written relative to your current working directory
(`figures/` at startup, `results/<MODE>/` after you pick a tight-binding model).

Press Enter through the prompts for the default spinless nearest-neighbour
band structure.

<p align="center">
  <img src="docs/images/structure_preview.png" width="360" alt="84-site AFY cell">
  <img src="docs/images/brillouin_zone_kpath.png" width="360" alt="True first Brillouin zone with k-path">
</p>

## Layout

| Path | Role |
|------|------|
| `schwarzite_render.py` | Interactive entrypoint |
| `data/cif/AFY_nozeolite_relaxed.cif` | Required primitive-cell geometry |
| `docs/images/` | Example bands, structure, and BZ figures |
| `requirements.txt` | NumPy, SciPy, Matplotlib, ASE, Plotly |
| `results/`, `figures/` | Created on run (gitignored) |

## What the code does

- Loads the AFY CIF with ASE and builds periodic neighbour lists.
- Offers several spinless coupling models (nearest neighbour, extra selected
  hoppings, multi-shell / decay, boundary-only shells) and an optional
  spinful bond-SOC model.
- Constructs \(H(k)\) with Cartesian bond vectors in the Bloch phase
  (\(84\times 84\) spinless, \(168\times 168\) with SOC).
- Plots bands on the configured path \(Y \to \Gamma \to Z \to W_1 \to W_2 \to W_3 \to W_4\).
- Renders the first BZ as the reciprocal-lattice Wigner–Seitz cell, with the
  k-path and externally supplied reference markers \(W_1\)–\(W_4\).

The \(W_i\) markers are **inputs for visualisation**, not nodes discovered by
this code. Automated Weyl-candidate search and Berry/Chern routines exist in
the menu but are research diagnostics, not a claim that this model hosts Weyl
nodes.

## License

Original code in this repository is provided for inspection and reuse of the
workflow. Please cite the scientific source of the CIF and any external
reference coordinates separately from this repository.
