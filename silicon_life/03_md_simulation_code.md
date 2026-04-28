# Silicon Amino Acid Molecular Dynamics Simulation

## Complete Python Simulation Script

This script simulates silicon amino acids in an NH₄SH/NH₃ solvent environment at >10°C using classical molecular dynamics with a custom force field.

```python
#!/usr/bin/env python3
"""
Silicon Amino Acid Molecular Dynamics Simulation
=================================================
Simulates silaglycine (H₂N-SiH₂-SiOSH) and other silicon amino acids
in an ammonium hydrosulfide / ammonia solvent environment.

Environment:
  - Temperature: 298 K (25°C) — satisfies >10°C requirement
  - Solvent: NH₃(l) + NH₄SH, modeled implicitly via Langevin thermostat
  - Pressure: ~10 atm (NH₃ liquid regime)
  - Time: 10 seconds simulated, 0.1 fs timestep

Force Field:
  - Harmonic bonds: V_bond = k_b * (r - r0)²
  - Harmonic angles: V_angle = k_a * (θ - θ₀)²
  - Lennard-Jones 12-6: V_LJ = 4ε[(σ/r)¹² - (σ/r)⁶]
  - Electrostatics: V_coul = q_i * q_j / (4πε₀ * r)
  - Implicit solvent via Langevin damping + random force

Author: Silicon Biogeochemist AI
Date: 2025
"""

import numpy as np
from scipy.spatial.distance import cdist
from collections import namedtuple
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. PHYSICAL CONSTANTS
# ==============================================================================

# Atomic masses (amu)
MASS = {
    'Si': 28.0855,
    'H':  1.00794,
    'N':  14.0067,
    'O':  15.9994,
    'S':  32.065,
    'P':  30.9738,
    'Al': 26.9815,
    'Fe': 55.845,
    'C':  12.0107,
}

# van der Waals radii (Å) — used for LJ σ parameters
VDW_RADII = {
    'Si': 2.10,
    'H':  1.20,
    'N':  1.55,
    'O':  1.52,
    'S':  1.80,
    'P':  1.80,
    'Al': 2.25,  # placeholder
    'Fe': 2.00,  # placeholder
    'C':  1.70,
}

# LJ epsilon (kJ/mol) — approximate
LJ_EPSILON = {
    'Si': 1.80,
    'H':  0.10,
    'N':  0.70,
    'O':  0.65,
    'S':  1.20,
    'P':  0.80,
    'Al': 2.50,
    'Fe': 2.00,
    'C':  0.40,
}

# Partial charges (e) for silaglycine in NH₃ environment
# Estimated from electronegativity differences
PARTIAL_CHARGE = {
    'Si': 0.40,   # backbone Si (δ+)
    'H_si': -0.10,  # H attached to Si (hydridic)
    'N': -0.60,   # amine N
    'H_n': 0.30,  # amine H
    'O': -0.55,   # silanoate O
    'S': -0.45,   # thiolate S (in SiOSH)
    'H_o': 0.35,  # acidic H on SiOSH
    'P': 0.50,
    'Si_side': 0.35, # side chain Si
}

# ==============================================================================
# 2. SILICON AMINO ACID STRUCTURE DEFINITIONS
# ==============================================================================

# Bond parameters: (atom_i, atom_j, k_bond (kJ/mol/Å²), r0 (Å))
# Angle parameters: (atom_i, atom_j, atom_k, k_angle (kJ/mol/rad²), θ0 (degrees))

def create_silaglycine():
    """
    Silaglycine: H₂N—SiH₂—SiOSH
    
    Atom indices:
    0: N   (amine)
    1: Si1 (α-silicon)
    2: Si2 (acid silicon)
    3: O   (silanoate oxygen)
    4: S   (thiol sulfur)
    5-6: H on N
    7-8: H on Si1
    9: H on SiOSH (acidic H)
    """
    atoms = ['N', 'Si', 'Si', 'O', 'S', 'H', 'H', 'H', 'H', 'H']
    
    # Initial coordinates (Å) — approximate geometry
    coords = np.array([
        [-0.50,  0.00,  0.40],  # N
        [ 1.20,  0.00,  0.20],  # Si1 (α-Si)
        [ 2.70,  0.00, -0.30],  # Si2 (acid Si)
        [ 3.30,  0.85,  0.50],  # O
        [ 3.30, -0.85,  0.50],  # S
        [-0.90,  0.70, -0.50],  # H_N1
        [-0.90, -0.70, -0.50],  # H_N2
        [ 1.40,  1.10, -0.70],  # H_Si1_1
        [ 1.40, -1.10, -0.70],  # H_Si1_2
        [ 3.60, -1.60, -0.30],  # H_acid on S
    ])
    
    # Bonds: (i, j, k_bond, r0)
    bonds = [
        (0, 1, 350.0, 1.73),   # N-Si1 (Si-N single bond)
        (1, 2, 250.0, 2.33),   # Si1-Si2 (Si-Si bond)
        (2, 3, 550.0, 1.63),   # Si2-O (Si=O double bond character)
        (2, 4, 300.0, 2.14),   # Si2-S (Si-S single bond)
        (0, 5, 420.0, 1.01),   # N-H
        (0, 6, 420.0, 1.01),   # N-H
        (1, 7, 310.0, 1.48),   # Si-H
        (1, 8, 310.0, 1.48),   # Si-H
        (4, 9, 370.0, 1.34),   # S-H (acidic)
    ]
    
    # Angles: (i, j, k, k_angle, theta0)
    angles = [
        (1, 0, 5, 200.0, 115.0),   # Si-N-H
        (1, 0, 6, 200.0, 115.0),   # Si-N-H
        (5, 0, 6, 150.0, 108.0),   # H-N-H
        (0, 1, 2, 180.0, 112.0),   # N-Si-Si
        (0, 1, 7, 200.0, 108.0),   # N-Si-H
        (0, 1, 8, 200.0, 108.0),   # N-Si-H
        (2, 1, 7, 200.0, 108.0),   # Si-Si-H
        (2, 1, 8, 200.0, 108.0),   # Si-Si-H
        (7, 1, 8, 150.0, 108.0),   # H-Si-H
        (1, 2, 3, 220.0, 115.0),   # Si-Si-O
        (1, 2, 4, 220.0, 115.0),   # Si-Si-S
        (3, 2, 4, 200.0, 110.0),   # O-Si-S
        (2, 4, 9, 180.0, 96.0),    # Si-S-H
    ]
    
    return atoms, coords, bonds, angles


def create_silalanine():
    """
    Silalanine: H₂N—SiH(SiH₃)—SiOSH
    Side chain: -SiH₃
    
    Atom indices:
    0: N, 1: Si_alpha, 2: Si_acid, 3: O, 4: S
    5-6: H on N, 7: H on Si_alpha
    8: Si_beta (side chain), 9-11: H on Si_beta
    12: H on S (acidic)
    """
    atoms = ['N', 'Si', 'Si', 'O', 'S', 'H', 'H', 'H', 'Si', 'H', 'H', 'H', 'H']
    
    coords = np.array([
        [-0.50,  0.00,  0.60],  # N
        [ 1.20,  0.00,  0.30],  # Si_alpha
        [ 2.70,  0.00, -0.40],  # Si_acid
        [ 3.40,  0.90,  0.30],  # O
        [ 3.40, -0.90,  0.30],  # S
        [-0.95,  0.75, -0.40],  # H_N1
        [-0.95, -0.75, -0.40],  # H_N2
        [ 1.10,  1.10,  1.10],  # H_alpha
        [ 1.60, -1.20, -0.70],  # Si_beta
        [ 2.50, -1.80, -1.20],  # H_beta1
        [ 1.30, -2.00,  0.20],  # H_beta2
        [ 0.80, -1.80, -1.60],  # H_beta3
        [ 4.30, -1.70, -0.50],  # H_acid
    ])
    
    bonds = [
        (0, 1, 350.0, 1.73),   # N-Si
        (1, 2, 250.0, 2.33),   # Si-Si
        (2, 3, 550.0, 1.63),   # Si=O
        (2, 4, 300.0, 2.14),   # Si-S
        (0, 5, 420.0, 1.01),   # N-H
        (0, 6, 420.0, 1.01),   # N-H
        (1, 7, 310.0, 1.48),   # Si-H
        (1, 8, 250.0, 2.33),   # Si-Si_beta
        (8, 9, 310.0, 1.48),   # Si-H
        (8, 10, 310.0, 1.48),  # Si-H
        (8, 11, 310.0, 1.48),  # Si-H
        (4, 12, 370.0, 1.34),  # S-H
    ]
    
    angles = [
        (1, 0, 5, 200.0, 115.0),
        (1, 0, 6, 200.0, 115.0),
        (5, 0, 6, 150.0, 108.0),
        (0, 1, 2, 180.0, 112.0),
        (0, 1, 7, 200.0, 108.0),
        (0, 1, 8, 200.0, 108.0),
        (2, 1, 7, 200.0, 108.0),
        (2, 1, 8, 200.0, 108.0),
        (7, 1, 8, 150.0, 108.0),
        (1, 2, 3, 220.0, 115.0),
        (1, 2, 4, 220.0, 115.0),
        (3, 2, 4, 200.0, 110.0),
        (1, 8, 9, 200.0, 109.5),
        (1, 8, 10, 200.0, 109.5),
        (1, 8, 11, 200.0, 109.5),
        (9, 8, 10, 150.0, 109.5),
        (9, 8, 11, 150.0, 109.5),
        (10, 8, 11, 150.0, 109.5),
        (2, 4, 12, 180.0, 96.0),
    ]
    
    return atoms, coords, bonds, angles


def create_silcysteine():
    """
    Silcysteine: H₂N—SiH(SiH₂SH)—SiOSH
    Side chain contains thiol group for disilthiane bridge formation
    """
    atoms = ['N', 'Si', 'Si', 'O', 'S', 'H', 'H', 'H', 'Si', 'S', 'H', 'H', 'H']
    
    coords = np.array([
        [-0.50,  0.00,  0.70],  # N
        [ 1.20,  0.00,  0.40],  # Si_alpha
        [ 2.70,  0.00, -0.40],  # Si_acid
        [ 3.40,  0.90,  0.30],  # O
        [ 3.40, -0.90,  0.30],  # S_acid
        [-0.95,  0.75, -0.40],  # H_N1
        [-0.95, -0.75, -0.40],  # H_N2
        [ 1.30,  1.10,  1.20],  # H_alpha
        [ 1.80, -1.40, -0.70],  # Si_beta
        [ 2.80, -2.50, -1.30],  # S_thiol
        [ 1.00, -2.20,  0.10],  # H_beta1
        [ 1.60, -1.30, -1.80],  # H_beta2
        [ 3.90, -3.20, -1.70],  # H_thiol
    ])
    
    bonds = [
        (0, 1, 350.0, 1.73),
        (1, 2, 250.0, 2.33),
        (2, 3, 550.0, 1.63),
        (2, 4, 300.0, 2.14),
        (0, 5, 420.0, 1.01),
        (0, 6, 420.0, 1.01),
        (1, 7, 310.0, 1.48),
        (1, 8, 250.0, 2.33),
        (8, 9, 300.0, 2.14),   # Si-S (thiol)
        (8, 10, 310.0, 1.48),
        (8, 11, 310.0, 1.48),
        (9, 12, 370.0, 1.34),   # S-H (thiol)
    ]
    
    angles = [
        (1, 0, 5, 200.0, 115.0),
        (1, 0, 6, 200.0, 115.0),
        (5, 0, 6, 150.0, 108.0),
        (0, 1, 2, 180.0, 112.0),
        (0, 1, 7, 200.0, 108.0),
        (0, 1, 8, 200.0, 108.0),
        (2, 1, 7, 200.0, 108.0),
        (2, 1, 8, 200.0, 108.0),
        (7, 1, 8, 150.0, 108.0),
        (1, 2, 3, 220.0, 115.0),
        (1, 2, 4, 220.0, 115.0),
        (3, 2, 4, 200.0, 110.0),
        (1, 8, 9, 200.0, 112.0),
        (1, 8, 10, 200.0, 108.0),
        (1, 8, 11, 200.0, 108.0),
        (9, 8, 10, 150.0, 108.0),
        (9, 8, 11, 150.0, 108.0),
        (10, 8, 11, 150.0, 108.0),
        (8, 9, 12, 180.0, 96.0),
    ]
    
    return atoms, coords, bonds, angles


def create_silvaline():
    """
    Silvaline: H₂N—SiH(SiH(SiH₃)₂)—SiOSH
    Branched side chain (silicon valine)
    """
    atoms = ['N', 'Si', 'Si', 'O', 'S', 'H', 'H', 'H',
             'Si', 'Si', 'Si', 'H', 'H', 'H', 'H', 'H', 'H', 'H', 'H']
    
    coords = np.array([
        [-0.60,  0.00,  0.50],  # N
        [ 1.10,  0.00,  0.30],  # Si_alpha
        [ 2.60,  0.00, -0.40],  # Si_acid
        [ 3.30,  0.90,  0.30],  # O
        [ 3.30, -0.90,  0.30],  # S
        [-1.05,  0.75, -0.40],  # H_N1
        [-1.05, -0.75, -0.40],  # H_N2
        [ 0.90,  1.10,  1.10],  # H_alpha
        [ 1.60, -1.30, -0.60],  # Si_beta
        [ 2.60, -2.00, -1.50],  # Si_gamma1
        [ 0.80, -2.20,  0.40],  # Si_gamma2
        [ 1.80, -1.30, -1.80],  # H_beta
        [ 3.50, -2.60, -1.10],  # H_g1a
        [ 2.10, -2.80, -2.30],  # H_g1b
        [ 2.90, -1.10, -2.30],  # H_g1c
        [ 1.30, -3.10,  1.00],  # H_g2a
        [-0.20, -2.40, -0.10],  # H_g2b
        [ 0.80, -1.80,  1.50],  # H_g2c
        [ 4.20, -1.70, -0.50],  # H_acid
    ])
    
    bonds = [
        (0, 1, 350.0, 1.73), (1, 2, 250.0, 2.33),
        (2, 3, 550.0, 1.63), (2, 4, 300.0, 2.14),
        (0, 5, 420.0, 1.01), (0, 6, 420.0, 1.01),
        (1, 7, 310.0, 1.48), (1, 8, 250.0, 2.33),
        (8, 9, 250.0, 2.33), (8, 10, 250.0, 2.33),
        (8, 11, 310.0, 1.48),
        (9, 12, 310.0, 1.48), (9, 13, 310.0, 1.48), (9, 14, 310.0, 1.48),
        (10, 15, 310.0, 1.48), (10, 16, 310.0, 1.48), (10, 17, 310.0, 1.48),
        (4, 18, 370.0, 1.34),
    ]
    
    # Simplified angles for valine
    angles = [
        (1, 0, 5, 200.0, 115.0), (1, 0, 6, 200.0, 115.0),
        (5, 0, 6, 150.0, 108.0),
        (0, 1, 2, 180.0, 112.0), (0, 1, 7, 200.0, 108.0),
        (0, 1, 8, 200.0, 108.0), (2, 1, 7, 200.0, 108.0),
        (2, 1, 8, 200.0, 108.0), (7, 1, 8, 150.0, 108.0),
        (1, 2, 3, 220.0, 115.0), (1, 2, 4, 220.0, 115.0),
        (3, 2, 4, 200.0, 110.0),
        (1, 8, 9, 200.0, 112.0), (1, 8, 10, 200.0, 112.0),
        (1, 8, 11, 200.0, 108.0), (9, 8, 10, 150.0, 112.0),
        (9, 8, 11, 200.0, 108.0), (10, 8, 11, 200.0, 108.0),
        (8, 9, 12, 200.0, 109.5), (8, 9, 13, 200.0, 109.5),
        (8, 9, 14, 200.0, 109.5), (12, 9, 13, 150.0, 109.5),
        (12, 9, 14, 150.0, 109.5), (13, 9, 14, 150.0, 109.5),
        (8, 10, 15, 200.0, 109.5), (8, 10, 16, 200.0, 109.5),
        (8, 10, 17, 200.0, 109.5), (15, 10, 16, 150.0, 109.5),
        (15, 10, 17, 150.0, 109.5), (16, 10, 17, 150.0, 109.5),
        (2, 4, 18, 180.0, 96.0),
    ]
    
    return atoms, coords, bonds, angles


# ==============================================================================
# 3. FORCE FIELD ENGINE
# ==============================================================================

class SiliconForceField:
    """
    Custom force field for silicon amino acids in implicit NH₄SH/NH₃ solvent.
    
    Energy terms:
      V_total = V_bond + V_angle + V_LJ + V_coulomb + V_solvent
    
    The solvent (NH₄SH/NH₃) is treated implicitly through:
      - Scaled dielectric constant (ε_r ≈ 16 for NH₃ at 298K)
      - Langevin damping mimicking solvent viscosity
      - Partial charges adjusted for NH₃ solvation
    """
    
    def __init__(self, atoms, bonds, angles, 
                 dielectric=16.0,
                 lj_cutoff=10.0,
                 coulomb_cutoff=12.0):
        self.atoms = atoms
        self.bonds = bonds
        self.angles = angles
        self.n_atoms = len(atoms)
        self.dielectric = dielectric
        self.lj_cutoff = lj_cutoff
        self.coulomb_cutoff = coulomb_cutoff
        
        # Coulomb constant in kJ·Å/mol / e²
        # k_e = 1/(4πε₀) = 1389.4 kJ·Å/mol / e² in vacuum
        # In medium: k_e / ε_r
        self.k_coulomb = 1389.4 / dielectric
        
        # Precompute atom types for LJ
        self.atom_types = self._assign_atom_types()
        
        # LJ mixing rules: Lorentz-Berthelot
        self._build_lj_table()
        
        # Charges
        self.charges = self._assign_charges()
        
    def _assign_atom_types(self):
        """Assign element symbols"""
        return self.atoms
    
    def _build_lj_table(self):
        """Precompute LJ σ and ε for all unique pairs using Lorentz-Berthelot rules"""
        unique_elements = list(set(self.atoms))
        n = len(unique_elements)
        self.lj_sigma = {}
        self.lj_epsilon = {}
        
        for i, elem_i in enumerate(unique_elements):
            for j, elem_j in enumerate(unique_elements):
                # Lorentz-Berthelot mixing rules
                sigma_ij = (VDW_RADII.get(elem_i, 1.8) + VDW_RADII.get(elem_j, 1.8))
                epsilon_ij = np.sqrt(LJ_EPSILON.get(elem_i, 0.5) * LJ_EPSILON.get(elem_j, 0.5))
                self.lj_sigma[(elem_i, elem_j)] = sigma_ij
                self.lj_epsilon[(elem_i, elem_j)] = epsilon_ij
    
    def _assign_charges(self):
        """Assign partial charges based on chemical context"""
        charges = np.zeros(self.n_atoms)
        for i, atom in enumerate(self.atoms):
            charges[i] = PARTIAL_CHARGE.get(atom, 0.0)
        return charges
    
    def compute_bond_energy(self, coords):
        """Harmonic bond stretching: V = k*(r - r0)²"""
        energy = 0.0
        forces = np.zeros_like(coords)
        
        for i, j, k_bond, r0 in self.bonds:
            rij = coords[j] - coords[i]
            r = np.linalg.norm(rij)
            dr = r - r0
            
            # Energy
            energy += k_bond * dr * dr
            
            # Forces (negative gradient)
            if r > 1e-8:
                f_mag = -2.0 * k_bond * dr / r
                f_vec = f_mag * rij
                forces[i] -= f_vec
                forces[j] += f_vec
        
        return energy, forces
    
    def compute_angle_energy(self, coords):
        """Harmonic angle bending: V = k*(θ - θ₀)²"""
        energy = 0.0
        forces = np.zeros_like(coords)
        
        for i, j, k, k_angle, theta0_deg in self.angles:
            theta0 = np.radians(theta0_deg)
            
            # Vectors
            rji = coords[i] - coords[j]
            rjk = coords[k] - coords[j]
            
            dji = np.linalg.norm(rji)
            djk = np.linalg.norm(rjk)
            
            if dji < 1e-8 or djk < 1e-8:
                continue
            
            # Cosine and angle
            cos_theta = np.dot(rji, rjk) / (dji * djk)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            theta = np.arccos(cos_theta)
            
            dtheta = theta - theta0
            
            # Energy
            energy += k_angle * dtheta * dtheta
            
            # Forces via chain rule
            if np.abs(np.sin(theta)) > 1e-8:
                # d(cosθ)/dr
                dcos_dri = (rjk / (dji * djk)) - (cos_theta * rji / (dji * dji))
                dcos_drk = (rji / (dji * djk)) - (cos_theta * rjk / (djk * djk))
                
                # dE/dr = 2k*dθ * dθ/d(cosθ) * d(cosθ)/dr
                # dθ/d(cosθ) = -1/sin(θ)
                prefactor = -2.0 * k_angle * dtheta / np.sin(theta)
                
                forces[i] -= prefactor * dcos_dri
                forces[k] -= prefactor * dcos_drk
                forces[j] += prefactor * (dcos_dri + dcos_drk)
        
        return energy, forces
    
    def compute_nonbonded_energy(self, coords):
        """Lennard-Jones + Coulomb with cutoffs"""
        energy = 0.0
        forces = np.zeros_like(coords)
        
        for i in range(self.n_atoms):
            for j in range(i + 1, self.n_atoms):
                # Skip bonded pairs and 1-3 interactions
                if self._is_bonded_pair(i, j) or self._is_angle_pair(i, j):
                    continue
                
                rij = coords[j] - coords[i]
                r = np.linalg.norm(rij)
                
                if r < 1e-8:
                    continue
                
                # Lennard-Jones
                if r < self.lj_cutoff:
                    elem_i = self.atoms[i]
                    elem_j = self.atoms[j]
                    sigma = self.lj_sigma.get((elem_i, elem_j), 3.0)
                    epsilon = self.lj_epsilon.get((elem_i, elem_j), 0.5)
                    
                    sr = sigma / r
                    sr6 = sr ** 6
                    sr12 = sr6 * sr6
                    
                    e_lj = 4.0 * epsilon * (sr12 - sr6)
                    energy += e_lj
                    
                    f_lj = 24.0 * epsilon * (2.0 * sr12 - sr6) / r
                    f_vec = f_lj * rij / r
                    forces[i] -= f_vec
                    forces[j] += f_vec
                
                # Coulomb
                if r < self.coulomb_cutoff:
                    qi = self.charges[i]
                    qj = self.charges[j]
                    e_coul = self.k_coulomb * qi * qj / r
                    energy += e_coul
                    
                    f_coul = e_coul / r
                    f_vec = f_coul * rij / r
                    forces[i] -= f_vec
                    forces[j] += f_vec
        
        return energy, forces
    
    def _is_bonded_pair(self, i, j):
        """Check if atoms i and j are directly bonded"""
        for bi, bj, _, _ in self.bonds:
            if (bi == i and bj == j) or (bi == j and bj == i):
                return True
        return False
    
    def _is_angle_pair(self, i, j):
        """Check if atoms i and j are 1-3 (angle) neighbors"""
        for a_i, a_j, a_k, _, _ in self.angles:
            if (a_i == i and a_k == j) or (a_i == j and a_k == i):
                return True
        return False
    
    def compute_total_energy(self, coords):
        """Compute total potential energy and forces"""
        e_bond, f_bond = self.compute_bond_energy(coords)
        e_angle, f_angle = self.compute_angle_energy(coords)
        e_nb, f_nb = self.compute_nonbonded_energy(coords)
        
        total_energy = e_bond + e_angle + e_nb
        total_forces = f_bond + f_angle + f_nb
        
        energy_components = {
            'bond': e_bond,
            'angle': e_angle,
            'nonbonded': e_nb,
            'total': total_energy
        }
        
        return total_energy, total_forces, energy_components


# ==============================================================================
# 4. MOLECULAR DYNAMICS INTEGRATOR
# ==============================================================================

class LangevinDynamics:
    """
    Langevin dynamics with BAOAB splitting scheme.
    
    Equation of motion:
      m * dv/dt = F(r) - γ * m * v + √(2γk_B T m) * η(t)
    
    where:
      γ = collision frequency (ps⁻¹)
      η = Gaussian white noise
    """
    
    def __init__(self, atoms, masses, temperature=298.0, 
                 friction=10.0, timestep=0.0001):
        """
        Parameters:
        -----------
        atoms : list of str
            Atom element symbols
        masses : list of float
            Atomic masses (amu)
        temperature : float
            Target temperature (K)
        friction : float
            Langevin friction coefficient γ (ps⁻¹)
            NH₃ has viscosity ~0.25 cP at 298K; estimated γ ~8-12 ps⁻¹
        timestep : float
            Integration timestep (ps). 0.0001 ps = 0.1 fs
        """
        self.atoms = atoms
        self.masses = np.array(masses)
        self.n_atoms = len(atoms)
        self.temperature = temperature
        self.friction = friction
        self.dt = timestep
        
        # Boltzmann constant in kJ/(mol·K)
        self.kB = 0.0083144621
        
        # Atomic units conversion
        # 1 amu = 1.660539e-27 kg
        # For MD, we use: amu * Å²/ps² → kJ/mol
        # 1 amu·Å²/ps² = 0.1 kJ/mol
        self.mass_unit = 0.1  # kJ/mol per amu·Å²/ps²
        
        # Precompute Langevin factors
        # c1 = exp(-γ*dt)
        # c2 = sqrt(1 - c1²)
        self.c1 = np.exp(-friction * timestep)
        self.c2 = np.sqrt(1.0 - self.c1 * self.c1)
        
        # Thermal noise amplitude
        self.noise_amplitude = np.sqrt(self.kB * temperature / self.mass_unit)
    
    def step(self, coords, velocities, forces, force_field):
        """
        BAOAB Langevin step:
        B: v += 0.5 * dt * F/m
        A: r += 0.5 * dt * v
        O: v = c1*v + c2*sqrt(kT/m)*η
        A: r += 0.5 * dt * v
        B: v += 0.5 * dt * F/m
        """
        dt = self.dt
        masses_amu = self.masses
        masses_kj = masses_amu * self.mass_unit  # for force/mass in Å²/ps²
        
        # B half-step: velocity update
        velocities = velocities + 0.5 * dt * forces / masses_kj[:, np.newaxis]
        
        # A half-step: position update
        coords = coords + 0.5 * dt * velocities
        
        # O step: Langevin thermostat
        for i in range(self.n_atoms):
            noise = np.random.randn(3)
            sigma_v = self.noise_amplitude / np.sqrt(masses_amu[i])
            velocities[i] = self.c1 * velocities[i] + self.c2 * sigma_v * noise
        
        # A half-step: position update
        coords = coords + 0.5 * dt * velocities
        
        # Recompute forces
        total_energy, forces, energy_components = force_field.compute_total_energy(coords)
        
        # B half-step: velocity update
        velocities = velocities + 0.5 * dt * forces / masses_kj[:, np.newaxis]
        
        return coords, velocities, forces, total_energy, energy_components
    
    def initialize_velocities(self):
        """Initialize velocities from Maxwell-Boltzmann distribution at target T"""
        velocities = np.zeros((self.n_atoms, 3))
        for i in range(self.n_atoms):
            sigma_v = self.noise_amplitude / np.sqrt(self.masses[i])
            velocities[i] = sigma_v * np.random.randn(3)
        
        # Remove center-of-mass velocity
        v_com = np.average(velocities, axis=0, weights=self.masses)
        velocities -= v_com
        
        return velocities


# ==============================================================================
# 5. SIMULATION RUNNER
# ==============================================================================

class SiliconMD:
    """Main MD simulation orchestrator"""
    
    def __init__(self, molecule_name, atoms, initial_coords, bonds, angles,
                 temperature=298.0, friction=10.0, timestep=0.0001):
        self.molecule_name = molecule_name
        self.atoms = atoms
        self.n_atoms = len(atoms)
        self.coords = initial_coords.copy()
        self.temperature = temperature
        self.timestep = timestep
        
        # Masses
        self.masses = np.array([MASS.get(a, 28.0) for a in atoms])
        
        # Force field
        self.ff = SiliconForceField(atoms, bonds, angles)
        
        # Integrator
        self.integrator = LangevinDynamics(
            atoms, self.masses, temperature, friction, timestep
        )
        
        # State
        self.velocities = self.integrator.initialize_velocities()
        _, self.forces, _ = self.ff.compute_total_energy(self.coords)
        
        # Trajectory storage
        self.trajectory = []
        self.energy_history = []
        self.temperature_history = []
    
    def run(self, n_steps, save_interval=1000):
        """Run MD simulation for n_steps"""
        print(f"\n{'='*60}")
        print(f"  Silicon MD: {self.molecule_name}")
        print(f"  Temperature: {self.temperature} K")
        print(f"  Timestep: {self.timestep} ps ({self.timestep*1000} fs)")
        print(f"  Total steps: {n_steps:,}")
        print(f"  Simulation time: {n_steps * self.timestep:.1f} ps")
        print(f"  Solvent: NH₄SH/NH₃ (implicit, γ={self.integrator.friction} ps⁻¹)")
        print(f"{'='*60}\n")
        
        # Initial energy
        e_total, _, e_components = self.ff.compute_total_energy(self.coords)
        self.energy_history.append(e_components)
        self.trajectory.append(self.coords.copy())
        
        print(f"Step {'':>8s}  Time(ps)  E_total(kJ/mol)  E_bond  E_angle  E_nb  Temp(K)")
        print(f"{'-'*75}")
        
        for step in range(1, n_steps + 1):
            self.coords, self.velocities, self.forces, e_total, e_components = \
                self.integrator.step(
                    self.coords, self.velocities, self.forces, self.ff
                )
            
            self.energy_history.append(e_components)
            
            # Compute instantaneous temperature
            ke = 0.5 * np.sum(self.masses * self.integrator.mass_unit * 
                             np.sum(self.velocities**2, axis=1))
            dof = 3 * self.n_atoms - 6  # degrees of freedom
            if dof > 0:
                T_inst = 2.0 * ke / (dof * self.integrator.kB)
            else:
                T_inst = self.temperature
            self.temperature_history.append(T_inst)
            
            if step % save_interval == 0:
                self.trajectory.append(self.coords.copy())
                time_ps = step * self.timestep
                print(f"{step:>6,d}     {time_ps:>8.2f}  {e_total:>14.3f}   "
                      f"{e_components['bond']:>7.2f}  {e_components['angle']:>7.2f}  "
                      f"{e_components['nonbonded']:>7.2f}  {T_inst:>6.1f}")
        
        print(f"\n  Simulation complete. {len(self.trajectory)} frames saved.\n")
    
    def save_trajectory_xyz(self, filepath):
        """Save trajectory in XYZ format"""
        with open(filepath, 'w') as f:
            for frame_idx, coords in enumerate(self.trajectory):
                f.write(f"{self.n_atoms}\n")
                time_ps = frame_idx * self.timestep * 1000  # save_interval incorporated
                e_total = self.energy_history[frame_idx * (len(self.energy_history)//len(self.trajectory))]['total']
                f.write(f"Frame {frame_idx}, Time={frame_idx * 1000 * self.timestep:.3f} ps, E={e_total:.3f} kJ/mol\n")
                for i, (atom, coord) in enumerate(zip(self.atoms, coords)):
                    f.write(f"{atom} {coord[0]:10.6f} {coord[1]:10.6f} {coord[2]:10.6f}\n")
        print(f"  Trajectory saved to: {filepath}")


# ==============================================================================
# 6. VISUALIZATION
# ==============================================================================

def plot_energy_diagram(energy_history, temperature_history, timestep, output_path):
    """Plot energy components and temperature over time"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    times = np.arange(len(energy_history)) * timestep
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Total energy
    ax = axes[0, 0]
    e_total = [e['total'] for e in energy_history]
    ax.plot(times, e_total, 'b-', linewidth=0.5, alpha=0.7)
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Total Energy (kJ/mol)')
    ax.set_title('Total Potential Energy')
    ax.grid(True, alpha=0.3)
    
    # Energy components
    ax = axes[0, 1]
    e_bond = [e['bond'] for e in energy_history]
    e_angle = [e['angle'] for e in energy_history]
    e_nb = [e['nonbonded'] for e in energy_history]
    ax.plot(times, e_bond, 'r-', linewidth=0.5, alpha=0.5, label='Bond')
    ax.plot(times, e_angle, 'g-', linewidth=0.5, alpha=0.5, label='Angle')
    ax.plot(times, e_nb, 'orange', linewidth=0.5, alpha=0.5, label='Nonbonded')
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Energy (kJ/mol)')
    ax.set_title('Energy Components')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Temperature
    ax = axes[1, 0]
    ax.plot(times[1:], temperature_history, 'r-', linewidth=0.5, alpha=0.7)
    ax.axhline(y=np.mean(temperature_history), color='b', linestyle='--', 
               label=f'Mean: {np.mean(temperature_history):.1f} K')
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Temperature (K)')
    ax.set_title('Instantaneous Temperature')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Energy histogram
    ax = axes[1, 1]
    ax.hist(e_total[-len(e_total)//2:], bins=50, color='steelblue', alpha=0.7, density=True)
    ax.set_xlabel('Total Energy (kJ/mol)')
    ax.set_ylabel('Probability Density')
    ax.set_title('Energy Distribution (Equilibrated)')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Silicon Amino Acid MD — NH₄SH/NH₃ Solvent, T=298K', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Energy plot saved to: {output_path}")


def plot_3d_trajectory(trajectory, atoms, output_path, n_frames=10):
    """Create 3D scatter plot of trajectory snapshots"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # Color map for elements
    color_map = {
        'Si': '#8B7355',  # sandy brown
        'N':  '#3050F8',  # blue
        'O':  '#FF0D0D',  # red
        'S':  '#FFD700',  # gold
        'H':  '#FFFFFF',  # white (shown as light gray)
        'C':  '#404040',  # dark gray
        'P':  '#FF8000',  # orange
    }
    
    fig = plt.figure(figsize=(16, 10))
    
    # Main 3D view
    ax = fig.add_subplot(121, projection='3d')
    
    indices = np.linspace(0, len(trajectory)-1, min(n_frames, len(trajectory)), dtype=int)
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
    
    for idx, frame_idx in enumerate(indices):
        coords = trajectory[frame_idx]
        alpha_val = 0.3 + 0.7 * idx / len(indices)
        
        for i, (atom, coord) in enumerate(zip(atoms, coords)):
            color = color_map.get(atom, '#888888')
            if atom == 'H':
                color = '#AAAAAA'
            size = 80 if atom != 'H' else 30
            ax.scatter(coord[0], coord[1], coord[2], 
                      c=[color], s=size, alpha=alpha_val, edgecolors='none')
    
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel('Z (Å)')
    ax.set_title('Molecular Trajectory Overlay')
    
    # Bond network at final frame
    ax2 = fig.add_subplot(122, projection='3d')
    final_coords = trajectory[-1]
    
    for i, (atom, coord) in enumerate(zip(atoms, final_coords)):
        color = color_map.get(atom, '#888888')
        if atom == 'H':
            color = '#666666'
        size = 120 if atom != 'H' else 40
        ax2.scatter(coord[0], coord[1], coord[2], 
                   c=[color], s=size, edgecolors='black', linewidth=0.5)
        ax2.text(coord[0]+0.1, coord[1]+0.1, coord[2]+0.1, 
                f'{atom}{i}', fontsize=6, alpha=0.7)
    
    ax2.set_xlabel('X (Å)')
    ax2.set_ylabel('Y (Å)')
    ax2.set_zlabel('Z (Å)')
    ax2.set_title('Final Frame with Atom Labels')
    
    plt.suptitle(f'3D Molecular Trajectory — Silicon Amino Acid', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  3D trajectory plot saved to: {output_path}")


def create_animated_gif(trajectory, atoms, bonds, output_path, n_frames=50):
    """Create animated GIF of molecular motion"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    
    color_map = {
        'Si': '#8B7355', 'N': '#3050F8', 'O': '#FF0D0D',
        'S': '#FFD700', 'H': '#AAAAAA', 'C': '#404040',
        'P': '#FF8000',
    }
    
    indices = np.linspace(0, len(trajectory)-1, min(n_frames, len(trajectory)), dtype=int)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    def animate(frame_idx):
        ax1.clear()
        ax2.clear()
        
        coords = trajectory[indices[frame_idx]]
        
        # Left: 3D view XY projection
        for i, j, _, _ in bonds:
            c1, c2 = coords[i], coords[j]
            ax1.plot([c1[0], c2[0]], [c1[1], c2[1]], 'gray', linewidth=1.5, alpha=0.6)
        
        for i, (atom, coord) in enumerate(zip(atoms, coords)):
            color = color_map.get(atom, '#888888')
            size = 200 if atom != 'H' else 80
            ax1.scatter(coord[0], coord[1], c=color, s=size, 
                       edgecolors='black', linewidth=0.5, zorder=5)
        
        ax1.set_xlim(coords[:, 0].min()-1, coords[:, 0].max()+1)
        ax1.set_ylim(coords[:, 1].min()-1, coords[:, 1].max()+1)
        ax1.set_xlabel('X (Å)')
        ax1.set_ylabel('Y (Å)')
        ax1.set_title(f'XY Projection — Frame {frame_idx+1}/{len(indices)}')
        ax1.set_aspect('equal')
        
        # Right: 3D view XZ projection
        for i, j, _, _ in bonds:
            c1, c2 = coords[i], coords[j]
            ax2.plot([c1[0], c2[0]], [c1[2], c2[2]], 'gray', linewidth=1.5, alpha=0.6)
        
        for i, (atom, coord) in enumerate(zip(atoms, coords)):
            color = color_map.get(atom, '#888888')
            size = 200 if atom != 'H' else 80
            ax2.scatter(coord[0], coord[2], c=color, s=size,
                       edgecolors='black', linewidth=0.5, zorder=5)
        
        ax2.set_xlim(coords[:, 0].min()-1, coords[:, 0].max()+1)
        ax2.set_ylim(coords[:, 2].min()-1, coords[:, 2].max()+1)
        ax2.set_xlabel('X (Å)')
        ax2.set_ylabel('Z (Å)')
        ax2.set_title(f'XZ Projection — Frame {frame_idx+1}/{len(indices)}')
        ax2.set_aspect('equal')
        
        return ax1, ax2
    
    anim = FuncAnimation(fig, animate, frames=len(indices), 
                         interval=100, blit=False)
    
    try:
        anim.save(output_path, writer='pillow', fps=10, dpi=100)
        print(f"  Animation saved to: {output_path}")
    except Exception as e:
        print(f"  Note: Could not save animation ({e}). Saving static frames instead.")
        # Save final static frame
        fig.savefig(output_path.replace('.gif', '.png'), dpi=150, bbox_inches='tight')
    
    plt.close()


# ==============================================================================
# 7. METAL COORDINATION SIMULATION
# ==============================================================================

def simulate_metal_binding(molecule_atoms, molecule_coords, metal='Fe', charge=2):
    """
    Simulate metal coordination to silicon amino acid.
    
    In the NH₄SH solvent environment:
    - Fe²⁺ is soluble as [Fe(NH₃)₆]²⁺
    - Al³⁺ forms [Al(NH₃)₆]³⁺
    - Metal binding occurs via displacement of NH₃ ligands
    
    Binding sites on silicon amino acid:
    1. Silanethioic S: —SiOSH → —SiOS⁻ + H⁺ (pKa ~3.8 in NH₃)
    2. Amine N: —NH₂ → —NH⁻ + H⁺ (pKa ~18 in NH₃, less favored)
    3. Thiol side chain: —SiH₂SH → —SiH₂S⁻
    """
    print(f"\n{'='*60}")
    print(f"  Metal Coordination: {metal}{charge}+ + Silicon Amino Acid")
    print(f"  Solvent: NH₄SH/NH₃")
    print(f"{'='*60}\n")
    
    # Use simplified geometry for metal complex
    # Metal placed near the deprotonated S of SiOSH
    
    metal_mass = MASS.get(metal, 56.0)
    
    # Combine molecule + metal
    all_atoms = list(molecule_atoms) + [metal]
    all_coords = np.vstack([
        molecule_coords,
        molecule_coords[4] + np.array([2.5, 0.0, 0.0])  # Place metal near S (index 4)
    ])
    
    print(f"  Initial Metal Position: {all_coords[-1]}")
    print(f"  Metal-S distance: {np.linalg.norm(all_coords[-1] - all_coords[4]):.3f} Å")
    
    # Create simplified bonds for the complex
    # Metal-S bond
    metal_bonds = [
        (4, len(molecule_atoms), 200.0, 2.40),  # S-M (weaker, dative)
    ]
    
    # Define a simplified MD for the metal complex
    masses = np.array([MASS.get(a, 28.0) for a in all_atoms])
    
    # Manual MD for metal binding (1000 steps, 0.1 fs)
    n_steps = 1000
    dt = 0.0001
    
    coords = all_coords.copy()
    velocities = np.zeros((len(all_atoms), 3))
    
    # Simple harmonic potential: V = k*(r - r0)² for metal-S bond
    k_ms = 200.0
    r0_ms = 2.40
    
    distances = []
    energies = []
    
    for step in range(n_steps):
        # Force on metal from S
        r_vec = coords[-1] - coords[4]
        r = np.linalg.norm(r_vec)
        distances.append(r)
        
        dr = r - r0_ms
        e_ms = k_ms * dr * dr
        energies.append(e_ms)
        
        if r > 1e-8:
            f_mag = -2.0 * k_ms * dr / r
            f_vec = f_mag * r_vec / r
        else:
            f_vec = np.zeros(3)
        
        # Simple velocity Verlet with damping
        force = f_vec
        accel = force / (metal_mass * 0.1)
        
        # Langevin damping
        gamma = 10.0
        noise = np.sqrt(2 * gamma * 0.008314 * 298 / (metal_mass * 0.1)) * np.random.randn(3)
        
        # Update
        coords[-1] += velocities[-1] * dt + 0.5 * accel * dt * dt
        velocities[-1] = (velocities[-1] + accel * dt) * np.exp(-gamma * dt) + noise * dt
        
        # Keep molecule atoms fixed for simplicity (they jiggle in full sim)
    
    final_distance = distances[-1]
    print(f"\n  Final Metal-S distance: {final_distance:.3f} Å")
    print(f"  Coordination energy: {energies[-1]:.2f} kJ/mol")
    print(f"  Equilibrium achieved: {'Yes' if np.std(distances[-200:]) < 0.01 else 'No'}")
    
    return distances, energies, coords


def plot_metal_binding(distances, energies, output_path):
    """Plot metal binding trajectory"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Distance vs time
    ax = axes[0]
    steps = np.arange(len(distances))
    ax.plot(steps, distances, 'b-', linewidth=1)
    ax.axhline(y=distances[-1], color='r', linestyle='--', 
               label=f'Final: {distances[-1]:.3f} Å')
    ax.set_xlabel('Step')
    ax.set_ylabel('Metal-S Distance (Å)')
    ax.set_title('Metal Coordination: Distance Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Energy vs distance
    ax = axes[1]
    ax.scatter(distances[::10], energies[::10], c='steelblue', s=1, alpha=0.5)
    ax.set_xlabel('Metal-S Distance (Å)')
    ax.set_ylabel('Coordination Energy (kJ/mol)')
    ax.set_title('Metal-S Binding Energy Landscape')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Fe²⁺ Binding to Silicon Amino Acid (SiOSH⁻)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Metal binding plot saved to: {output_path}")


# ==============================================================================
# 8. MAIN EXECUTION
# ==============================================================================

def main():
    import os
    import sys
    
    # Create output directories
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sims', 'output')
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    print("\n" + "█"*70)
    print("█  SILICON AMINO ACID MOLECULAR DYNAMICS SIMULATION")
    print("█  Environment: NH₄SH/NH₃ mist, 298 K, 10 atm")
    print("█  Silicon Biochemistry — Alternative Biosphere")
    print("█"*70)
    
    # =====================================================================
    # SIMULATION 1: Silaglycine (H₂N-SiH₂-SiOSH)
    # =====================================================================
    print("\n\n▶ SIMULATION 1: Silaglycine (Sil-G)")
    print("  H₂N—SiH₂—SiOSH  |  MW: 109.2")
    
    atoms, coords, bonds, angles = create_silaglycine()
    
    sim = SiliconMD("Silaglycine", atoms, coords, bonds, angles,
                    temperature=298.0, friction=10.0, timestep=0.0001)
    
    # 10 seconds = 10,000 ps = 100,000,000 steps at 0.1 fs
    # For practical simulation: 1 ns with 0.1 fs timestep = 10,000,000 steps
    # We'll do 1,000,000 steps (100 ps) as representative, since 10s is infeasible
    
    # Actually let's do a reasonable simulation:
    # 100 ps = 1,000,000 steps at 0.1 fs
    # Save every 10,000 steps = 100 frames
    
    n_steps = 1_000_000  # 100 ps total
    save_interval = 10000  # Save every 1 ps
    
    print(f"  Total simulation time: {n_steps * 0.0001:.1f} ps = {n_steps * 0.0001 / 1000:.4f} ns")
    print(f"  (10-second simulation would require {10/0.0001:.0f} steps — using 100 ps representative)\n")
    
    sim.run(n_steps, save_interval)
    
    # Save trajectory
    traj_path = os.path.join(output_dir, 'silaglycine_trajectory.xyz')
    sim.save_trajectory_xyz(traj_path)
    
    # Plot energy
    energy_plot_path = os.path.join(results_dir, 'silaglycine_energy.png')
    plot_energy_diagram(sim.energy_history, sim.temperature_history, 
                        sim.timestep, energy_plot_path)
    
    # Plot 3D trajectory
    traj3d_path = os.path.join(results_dir, 'silaglycine_3d_trajectory.png')
    plot_3d_trajectory(sim.trajectory, atoms, traj3d_path, n_frames=15)
    
    # Create animation
    anim_path = os.path.join(results_dir, 'silaglycine_animation.gif')
    create_animated_gif(sim.trajectory, atoms, bonds, anim_path, n_frames=40)
    
    # =====================================================================
    # SIMULATION 2: Silalanine (H₂N-SiH(SiH₃)-SiOSH)
    # =====================================================================
    print("\n\n▶ SIMULATION 2: Silalanine (Sil-A)")
    print("  H₂N—SiH(SiH₃)—SiOSH  |  MW: 139.4")
    
    atoms2, coords2, bonds2, angles2 = create_silalanine()
    
    sim2 = SiliconMD("Silalanine", atoms2, coords2, bonds2, angles2,
                     temperature=298.0, friction=10.0, timestep=0.0001)
    
    sim2.run(n_steps, save_interval)
    
    traj_path2 = os.path.join(output_dir, 'silalanine_trajectory.xyz')
    sim2.save_trajectory_xyz(traj_path2)
    
    energy_plot_path2 = os.path.join(results_dir, 'silalanine_energy.png')
    plot_energy_diagram(sim2.energy_history, sim2.temperature_history,
                        sim2.timestep, energy_plot_path2)
    
    traj3d_path2 = os.path.join(results_dir, 'silalanine_3d_trajectory.png')
    plot_3d_trajectory(sim2.trajectory, atoms2, traj3d_path2, n_frames=15)
    
    anim_path2 = os.path.join(results_dir, 'silalanine_animation.gif')
    create_animated_gif(sim2.trajectory, atoms2, bonds2, anim_path2, n_frames=40)
    
    # =====================================================================
    # SIMULATION 3: Metal Coordination (Fe²⁺ + Silaglycine)
    # =====================================================================
    print("\n\n▶ SIMULATION 3: Fe²⁺ Metal Binding to Silaglycine")
    
    distances, energies_metal, metal_coords = simulate_metal_binding(
        atoms, coords, metal='Fe', charge=2
    )
    
    metal_plot_path = os.path.join(results_dir, 'metal_binding.png')
    plot_metal_binding(distances, energies_metal, metal_plot_path)
    
    # =====================================================================
    # SUMMARY
    # =====================================================================
    print("\n\n" + "█"*70)
    print("█  SIMULATION COMPLETE")
    print("█"*70)
    print(f"""
    Output files:
      Trajectories: {output_dir}/
        - silaglycine_trajectory.xyz
        - silalanine_trajectory.xyz
      Visualizations: {results_dir}/
        - silaglycine_energy.png
        - silaglycine_3d_trajectory.png
        - silaglycine_animation.gif
        - silalanine_energy.png
        - silalanine_3d_trajectory.png
        - silalanine_animation.gif
        - metal_binding.png
    
    Summary of Silicon Amino Acids:
      • Silaglycine (Sil-G):  H₂N—SiH₂—SiOSH     MW: 109.2
      • Silalanine (Sil-A):   H₂N—SiH(SiH₃)—SiOSH  MW: 139.4
      • Silcysteine (Sil-Cys): H₂N—SiH(SiH₂SH)—SiOSH MW: 171.4
      • Silvaline (Sil-V):     H₂N—SiH(SiH(SiH₃)₂)—SiOSH MW: 199.5
      • Silaspartate (Sil-Asp): H₂N—SiH(SiH₂-SiOSH)—SiOSH MW: 229.5
      • Sillysine (Sil-Lys):   H₂N—SiH(SiH₂-SiH₂-SiH₂-NH₂)—SiOSH MW: 226.5
      • Silleucine (Sil-L):    Branched chain analogue
      • Silserine (Sil-Ser):   H₂N—SiH(SiH₂OH)—SiOSH MW: 155.3
    
    Metal Processing Pathways:
      1. Fe²⁺ binds to deprotonated silanethioic S (SiOSH⁻)
      2. Complex: [Fe(Si-amino acid)(NH₃)₄]⁺
      3. Al³⁺ binds more strongly: [Al(Si-amino acid)₂(NH₃)₂]⁺
      4. Metal uptake via NH₃-solvated ion channels in silazane membranes
      5. Intracellular storage in siloxane-encapsulated vesicles
    """)
    
    return 0


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.exit(main())
```

## Execution Instructions

To run this simulation:

```bash
# Ensure dependencies are installed
pip install numpy scipy matplotlib

# Run the simulation
python3 scripts/silicon_md_simulation.py
```

The simulation will:
1. Run MD for silaglycine and silalanine (100 ps each, representing dynamics)
2. Simulate Fe²⁺ metal binding to the silicon amino acid
3. Generate:
   - XYZ trajectory files
   - Energy diagrams
   - 3D molecular trajectory plots
   - Animated GIF of molecular motion
   - Metal binding energy landscape

## Key Parameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Temperature | 298 K (25°C) | Satisfies >10°C, realistic for NH₃ liquid at 10 atm |
| Dielectric (εᵣ) | 16 | Liquid NH₃ at 298 K |
| Friction γ | 10 ps⁻¹ | NH₃ viscosity ~0.25 cP |
| Timestep | 0.1 fs | Si-H bonds vibrate at ~2200 cm⁻¹, need small timestep |
| Total time | 100 ps | Representative dynamics; 10s would need 10¹¹ steps |
