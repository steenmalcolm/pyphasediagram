"""
Trace coexistence in a four-component mixture
=============================================

This example showcases how the framework can be extended to more complex systems.
Here, we investigate the coexistence manifold for a four-component mixture.
Since the number of free parameter is equal to six, but the number of coexistence conditions
is only four, we need an additional constraint such that the number of free parameter is
exactly one larger than the number of constraints.

In this example this additional constraint comes from keeping
the chemical potential of component 3 fixed.
We then iteratively build the coexistence curves for increasing values of the chemical potential.
We start by defining a custom stepper class that implements the residual and termination conditions
for this system and inherits from the base stepper class.
Testing automatic documentation generation
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

import pyphasediagram as ppd

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class FourCompStepper(ppd.stepper.base.BaseStepper):
    """Trace the constrained coexistence curves in a four-component mixture."""

    def __init__(self, chis: ArrayLike) -> None:
        chis_array = np.asarray(chis, dtype=float)
        if chis_array.shape != (4, 4):
            msg = f"chis must have shape (4, 4), but got {chis_array.shape}"
            raise ValueError(msg)

        self.chis = jnp.asarray(chis_array)
        self.chis_reduced = jnp.asarray(ppd.utils.reduce_chis(chis_array, ncomp=4))
        self.mu3_star: float = None

        super().__init__()

    def residual(self, phi: jnp.ndarray) -> jnp.ndarray:
        r"""Evaluate the constrained two-phase coexistence conditions.

        Parameters
        ----------
        phi : jax.Array
            Phase compositions with shape ``(6,)`` and ordering
            ``[phi1_a, phi2_a, phi3_a, phi1_b, phi2_b, phi3_b]``.

        Returns
        -------
        jax.Array
            Five residuals: equal exchange chemical potentials of components 1 and 2,
            fixed chemical potential of component 3 in both phases and equal pressure
        Notes
        -----
        The five constraints are equl chemical potentail of components 1 and 2 (2 constraints),
        fixed chemical potential of component 3 (2 constraints), and equal pressure (1 constraint).

        """
        phis_phase = phi.reshape(2, 3)
        phi0_phase = 1 - phis_phase.sum(axis=1)
        chi_prod = phis_phase @ self.chis_reduced.T

        mu = jnp.log(phis_phase) - jnp.log(phi0_phase)[:, None] + chi_prod
        mu12_diff = mu[0, :2] - mu[1, :2]

        mu3_fixed = jnp.array([mu[0, 2] - self.mu3_star, mu[1, 2] - self.mu3_star])

        pressure = -jnp.log(phi0_phase)
        pressure += 0.5 * (phis_phase * chi_prod).sum(axis=1)
        pressure_diff = pressure[0] - pressure[1]

        return jnp.hstack((mu12_diff, mu3_fixed, pressure_diff))

    def is_terminate(self, phi: jnp.ndarray) -> jnp.ndarray:
        """
        Stop tracing if the phases are too close or any phase has nonpositive volume fractions.

        Parameters
        ----------
        phi : jax.Array
            Phase compositions with shape ``(6,)`` and ordering
            ``[phi1_a, phi2_a, phi3_a, phi1_b, phi2_b, phi3_b]``.

        Returns
        -------
        jax.Array
            Scalar Boolean array.
        """
        close = jnp.linalg.norm(phi[3:] - phi[:3]) < 1e-3
        nonpositive = jnp.any(phi <= 0.0)
        nonpositive = jnp.logical_or(nonpositive, phi[:3].sum() >= 1)
        nonpositive = jnp.logical_or(nonpositive, phi[3:].sum() >= 1)
        return jnp.logical_or(close, nonpositive)

    def run(
        self,
        phi_init: np.ndarray | jnp.ndarray,
        v_init: np.ndarray | jnp.ndarray,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Run the curve tracing algorithm for the four-component system.
        For a single run, we need the inital phase compositions and tangential vectors.
        The chemical potentail of the third component is kept fixed at phi_init.

        Parameters
        ----------
        phi_init : np.ndarray or jax.Array
            Initial phase compositions with shape ``(6,)``.
        v_init : np.ndarray or jax.Array
            Initial tangent directions with shape ``(2,)``.
        **kwargs : Any
            Additional keyword arguments passed to the parent class's run method.

        Returns
        -------
        phis : numpy.ndarray
            Traced compositions with shape ``(2, n // 2, k)``. The axes
            correspond to phase, independent component, and trace point.
        svs : numpy.ndarray
            Smallest Jacobian singular value at each trace point, with shape
            ``(k,)``.
        flags : list of str
            Status names encountered during tracing. Possible entries are
            ``"MAX_STEPS"``, ``"PROJECTION_FAIL"``, ``"NAN"``,
            ``"ANGLE_FAIL"``, and ``"CYCLED"``.
        """

        if self.mu3_star is not None:
            msg = (
                "Create a new FourCompStepper instance for each run to avoid "
                "reusing a chemical potential with the wrong fixed chemical potential."
            )
            raise RuntimeError(msg)
        # Calculate mu3_star from the initial composition
        phis_phase = phi_init.reshape(2, 3)
        phi0_phase = 1 - phis_phase.sum(axis=1)
        chi_prod = phis_phase @ self.chis_reduced.T
        mu = jnp.log(phis_phase) - jnp.log(phi0_phase)[:, None] + chi_prod
        self.mu3_star = mu[0, 2]
        return super().run(phi_init, v_init, **kwargs)


# %%
# Repeatedly trace curves at fixed chemical potential of the third component
# ----------------------------------------
# Next we from an initial point on the coexistence plane using `flory`
# we trace the constrained coexistence curves.
# This is repeated for increasing values of the mean composition of phi1,
# by which we systematically explore the coexistence plane.

if __name__ == "__main__":
    import flory
    import matplotlib.pyplot as plt

    num_comp = 4
    chis = [
        [0.0, -1.6, 0.9, 5.0],
        [-1.6, 0.0, 0.0, 1.9],
        [0.9, 0.0, 0.0, 0.5],
        [5.0, 1.9, 0.5, 0.0],
    ]
    # Keep phi2 dilute
    phi2_bar = 0.01
    rng = np.random.default_rng(42)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    # Plot where phi0 = 0
    ax.plot_trisurf(
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        color="gray",
        alpha=0.2,
        label=r"$\phi_0 = 0$",
    )

    # Trace curves for increased mean composition of phi1
    for i, phi1_bar in enumerate(np.linspace(0.01, 0.99, 10)):
        phii_bar = (1 - phi2_bar - phi1_bar) / 2
        phi_means = [phii_bar, phi1_bar, phi2_bar, phii_bar]
        if sum(phi_means) != 1 and any(phi < 0 for phi in phi_means):
            msg = "Invalid composition"
            raise ValueError(msg)

        # obtain initial coexisting phases using the `flory` package
        fh = flory.FloryHuggins(num_comp, chis)
        ensemble = flory.CanonicalEnsemble(num_comp, phi_means)
        finder = flory.CoexistingPhasesFinder(fh.interaction, fh.entropy, ensemble, rng=rng)
        phases = finder.run(progress=False).get_clusters()

        phis_init = np.array(phases.fractions[:, 1:]).flatten()
        # Check if two phases are found, otherwise skip
        if len(phis_init) != 6:
            continue

        # Initialize the tangential direction away from the physically admissible boundary
        v_init = -np.sign(phis_init - 0.5)
        stepper = FourCompStepper(chis)
        phis, svs, flags = stepper.run(phis_init, v_init)

        for phase in [0, 1]:
            if i == 0 and phase == 0:
                ax.plot(*phis[phase], color="C0", label="binodal")
            ax.plot(*phis[phase], color="C0")
        if i == 0:
            ax.scatter(*phis[0, :, -1], color="red", s=25, label="critical point")
        ax.scatter(*phis[0, :, -1], color="red", s=25)

    ax.set(xlabel=r"$\phi_1$", ylabel=r"$\phi_2$", zlabel=r"$\phi_3$")
    ax.view_init(elev=64, azim=147, roll=-125)
    ax.legend()
    plt.show()
