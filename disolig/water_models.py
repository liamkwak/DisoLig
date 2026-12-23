"""Rigid water probes for ligand–water pair energies. See WATER_MODELS.md for sources."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaterModel:
    """Site parameters ordered O, H1, H2, then M if present. Distances are in Å."""

    charges_e: tuple[float, ...]
    sigma_A: tuple[float, ...]
    epsilon_kcal_mol: tuple[float, ...]
    oh_A: float = 0.9572
    hoh_deg: float = 104.52
    m_weight: float = 0.0  # coefficient of each H displacement from O

    def sites(self, water_xyz: np.ndarray) -> np.ndarray:
        """Retain the QM oxygen, angle bisector, molecular plane and H ordering."""
        xyz = np.asarray(water_xyz, dtype=float)
        if xyz.shape != (3, 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite (3, 3) O, H1, H2 coordinates in Å")
        o = xyz[0]
        oh = xyz[1:] - o
        lengths = np.linalg.norm(oh, axis=1)
        if np.any(lengths < 1e-8):
            raise ValueError("Water O and H must occupy distinct positions")
        u, v = oh / lengths[:, None]
        # The sum and difference of equal-length vectors are orthogonal.
        forward, side = u + v, u - v
        a, b = np.linalg.norm(forward), np.linalg.norm(side)
        if min(a, b) < 1e-8:
            raise ValueError("Collinear water atoms cannot define an orientation")
        half = math.radians(self.hoh_deg) / 2
        center = self.oh_A * math.cos(half) * forward / a
        offset = self.oh_A * math.sin(half) * side / b
        result = [o, o + center + offset, o + center - offset]
        if self.m_weight:
            result.append(o + 2 * self.m_weight * center)
        return np.array(result)


# Zero epsilon disables LJ. Normalize unused sigma values to zero.
MODELS = {
    "a99sb-disp": WaterModel(
        charges_e=(0.0, 0.59, 0.59, -1.18),
        sigma_A=(3.165, 0.0, 0.0, 0.0),
        epsilon_kcal_mol=(0.238764, 0.0, 0.0, 0.0),
        m_weight=0.131937768,
    ),
    "opc": WaterModel(
        charges_e=(0.0, 0.679142, 0.679142, -1.358284),
        sigma_A=(3.166552081964338, 0.0, 0.0, 0.0),
        epsilon_kcal_mol=(0.212800813, 0.0, 0.0, 0.0),
        oh_A=0.87243313,
        hoh_deg=math.degrees(1.8081424254418306),
        m_weight=0.1477206094707121,
    ),
    # OPC3-B uses the OP3 charges and geometry. Its OW–OW LJEDIT override
    # applies only between waters. Use NONBON for ligand–water mixing.
    "opc3-b": WaterModel(
        charges_e=(-0.895170, 0.447585, 0.447585),
        sigma_A=(2 * 1.781499 / 2 ** (1 / 6), 0.0, 0.0),
        epsilon_kcal_mol=(0.185188, 0.0, 0.0),
        oh_A=0.978882,
        hoh_deg=math.degrees(2 * math.asin(1.598507 / (2 * 0.978882))),
    ),
    "tip3p": WaterModel(
        charges_e=(-0.834, 0.417, 0.417),
        sigma_A=(3.150752406575124, 0.0, 0.0),
        epsilon_kcal_mol=(0.152, 0.0, 0.0),
    ),
    "charmm-tip3p": WaterModel(
        charges_e=(-0.834, 0.417, 0.417),
        sigma_A=(3.150574226831496, 0.4000135244450124, 0.4000135244450124),
        epsilon_kcal_mol=(0.1521, 0.046, 0.046),
    ),
    "tip4p-d": WaterModel(
        charges_e=(0.0, 0.58, 0.58, -1.16),
        sigma_A=(3.165, 0.0, 0.0, 0.0),
        epsilon_kcal_mol=(0.223841, 0.0, 0.0, 0.0),
        m_weight=0.131937768,
    ),
    "tip4p-2005": WaterModel(
        charges_e=(0.0, 0.5564, 0.5564, -1.1128),
        sigma_A=(3.15890, 0.0, 0.0, 0.0),
        epsilon_kcal_mol=(0.774898 / 4.184, 0.0, 0.0, 0.0),
        m_weight=0.131937768,
    ),
    # ff03w-sc's OW_tip4p2005s mixes with new ligand types at 1.1 times
    # the TIP4P/2005 well depth. Its O–O override is checked in water_host.
    "ff03w-sc": WaterModel(
        charges_e=(0.0, 0.5564, 0.5564, -1.1128),
        sigma_A=(3.15890, 0.0, 0.0, 0.0),
        epsilon_kcal_mol=(0.93762658 / 4.184, 0.0, 0.0, 0.0),
        m_weight=0.131937768,
    ),
}
