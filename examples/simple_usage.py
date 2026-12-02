"""
Construct a ternary phase diagram
=================================

Build a symmetric Flory-Huggins mixture and plot its binodal curves,
spinodal curves, critical points, and phase regions.
"""

from pyphasediagram import PhaseDiagram


def main() -> None:
    chi = 2.7
    chis = [
        [0.0, chi, chi],
        [chi, 0.0, chi],
        [chi, chi, 0.0],
    ]

    diagram = PhaseDiagram(chis)
    diagram.build()
    diagram.plot_summary()


if __name__ == "__main__":
    main()
