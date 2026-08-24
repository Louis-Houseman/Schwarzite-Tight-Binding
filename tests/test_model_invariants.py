"""Numerical regression checks for stable, non-topological model invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import schwarzite_render as st


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "nn_selected_eigenvalues.json"
EIGENVALUE_ATOL = 1.0e-9
GEOMETRY_ATOL = 1.0e-10
SELECTED_INDICES = np.array([0, 1, 20, 41, 42, 63, 82, 83])


@pytest.fixture(scope="module")
def baseline() -> dict:
    """Return values captured from the unmodified ``push-to-github`` branch."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def nn_system() -> tuple:
    """Load the CIF and construct the default spinless NN model once."""
    atoms = st.load_cif(st.CIF_PATH)
    edges = st.build_model("nn", atoms)
    reciprocal = st.reciprocal_lattice(atoms.get_cell().array)
    return atoms, edges, reciprocal


def _selected_eigenvalues(
    atoms, edges: list[tuple], reciprocal: np.ndarray, k_cart: np.ndarray
) -> np.ndarray:
    hamiltonian = st.build_tb_hamiltonian_k(
        len(atoms),
        edges,
        k_cart,
        st.T_HOP,
        st.ONSITE,
        reciprocal_b=reciprocal,
    )
    return np.linalg.eigvalsh(hamiltonian)[SELECTED_INDICES]


def test_cif_and_default_model_dimensions(nn_system: tuple, baseline: dict) -> None:
    """The distributed structure and default NN graph retain their dimensions."""
    atoms, edges, reciprocal = nn_system
    hamiltonian = st.build_tb_hamiltonian_k(
        len(atoms),
        edges,
        np.zeros(3),
        st.T_HOP,
        st.ONSITE,
        reciprocal_b=reciprocal,
    )

    assert len(atoms) == baseline["atom_count"] == 84
    assert len(edges) == baseline["edge_count"] == 129
    assert hamiltonian.shape == tuple(baseline["hamiltonian_shape"]) == (84, 84)


@pytest.mark.parametrize(
    "fractional",
    [
        np.zeros(3),
        np.array([0.125, -0.25, 0.375]),
        np.array([-0.37, 0.19, 0.44]),
    ],
)
def test_bloch_hamiltonian_is_hermitian(
    nn_system: tuple, fractional: np.ndarray
) -> None:
    """H(k) equals its conjugate transpose at representative k-points."""
    atoms, edges, reciprocal = nn_system
    hamiltonian = st.build_tb_hamiltonian_k(
        len(atoms),
        edges,
        fractional @ reciprocal,
        st.T_HOP,
        st.ONSITE,
        reciprocal_b=reciprocal,
    )

    np.testing.assert_allclose(
        hamiltonian,
        hamiltonian.conj().T,
        rtol=0.0,
        atol=GEOMETRY_ATOL,
    )


def test_reciprocal_lattice_and_coordinate_round_trip(nn_system: tuple) -> None:
    """Row-vector real and reciprocal bases satisfy the documented convention."""
    atoms, _, reciprocal = nn_system
    cell = atoms.get_cell().array
    np.testing.assert_allclose(
        cell @ reciprocal.T,
        2.0 * np.pi * np.eye(3),
        rtol=0.0,
        atol=GEOMETRY_ATOL,
    )

    fractional = np.array([0.137, -0.281, 0.419])
    cartesian = fractional @ reciprocal
    recovered = cartesian @ np.linalg.inv(reciprocal)
    np.testing.assert_allclose(
        recovered,
        fractional,
        rtol=0.0,
        atol=GEOMETRY_ATOL,
    )


def test_first_bz_folding_is_reciprocally_periodic(nn_system: tuple) -> None:
    """Points separated by a reciprocal vector fold to the same true-BZ point."""
    _, _, reciprocal = nn_system
    fractional = np.array([0.125, -0.25, 0.375])
    k_cart = fractional @ reciprocal
    shifted = k_cart + reciprocal[0] - 2.0 * reciprocal[1]

    folded = st.reduce_k_cartesian_to_first_bz(k_cart, reciprocal)
    folded_shifted = st.reduce_k_cartesian_to_first_bz(shifted, reciprocal)
    np.testing.assert_allclose(
        folded_shifted,
        folded,
        rtol=0.0,
        atol=GEOMETRY_ATOL,
    )

    nonzero_g = st._generate_reciprocal_G_grid(reciprocal, 2)
    nonzero_g = nonzero_g[np.linalg.norm(nonzero_g, axis=1) > GEOMETRY_ATOL]
    lhs = nonzero_g @ folded
    rhs = 0.5 * np.einsum("ij,ij->i", nonzero_g, nonzero_g)
    assert np.all(lhs <= rhs + GEOMETRY_ATOL)


def test_selected_eigenvalues_match_prechange_baseline(
    nn_system: tuple, baseline: dict
) -> None:
    """Selected NN eigenvalues remain equal to the pre-refactor calculation."""
    atoms, edges, reciprocal = nn_system
    points = {
        "gamma": np.zeros(3),
        "fractional_test": np.array([0.125, -0.25, 0.375]) @ reciprocal,
        "periodic_shift": np.array([1.125, -0.25, 0.375]) @ reciprocal,
    }

    for name, k_cart in points.items():
        expected = np.array(
            [
                baseline["selected_eigenvalues"][name][str(index)]
                for index in SELECTED_INDICES
            ]
        )
        actual = _selected_eigenvalues(atoms, edges, reciprocal, k_cart)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.0,
            atol=EIGENVALUE_ATOL,
        )

    periodic = _selected_eigenvalues(
        atoms, edges, reciprocal, points["periodic_shift"]
    )
    unshifted = _selected_eigenvalues(
        atoms, edges, reciprocal, points["fractional_test"]
    )
    np.testing.assert_allclose(
        periodic,
        unshifted,
        rtol=0.0,
        atol=EIGENVALUE_ATOL,
    )
