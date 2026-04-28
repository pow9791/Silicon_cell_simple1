# Geochemical Basis & Solvent Determination for Silicon-Based Biosphere

## 1. Elemental Abundance Baseline (Earth's Crust + Hydrosphere + Atmosphere)

| Element | Crust (ppm) | Oceans (ppm) | Atmosphere | **Total Budget** |
|---------|-------------|--------------|------------|------------------|
| O       | 466,000     | 857,000      | 209,500     | **~490,000** (dominant) |
| Si      | 277,200     | 3            | —           | **277,200** |
| Al      | 81,300      | 0.002        | —           | **81,300** |
| H       | 1,400       | 107,800      | ~0.5        | **~5,000** (in H₂O) |
| S       | 350         | 905          | —           | **~900** |
| N       | 19          | 0.5          | 755,000      | **~755,000** (as N₂) |
| P       | 1,050       | 0.07         | —           | **1,050** |
| Fe      | 50,000      | 0.002        | —           | **50,000** |
| C       | 200         | 28           | 400          | **~500** |

## 2. The Constraint: [O] / [H] ≈ 0.01 (100× less oxygen than hydrogen)

In Earth's total inventory: O/H ≈ 490,000/5,000 ≈ **98:1** (oxygen dominant).

**Target world: O/H ≈ 1:100** — a radically reducing environment where hydrogen dominates oxygen by 100:1.

This means:
- H₂O is scarce — most hydrogen is present as H₂, NH₃, H₂S, SiH₄, CH₄
- Most oxygen is locked in silicate rocks (SiO₂, Al₂O₃) — NOT bioavailable
- Atmosphere is **strongly reducing**: H₂, NH₃, H₂S, CH₄, SiH₄ dominant
- Free O₂ is negligible

## 3. The Mist Solvent: Ammonium Hydrosulfide (NH₄SH) System

### 3.1 Physical Justification

At the specified temperature (>10°C, always), we need a liquid that:
- Is stable under reducing conditions
- Can dissolve silicon compounds
- Participates in biochemical reactions
- Forms a "mist" (aerosol liquid droplets in a gas)

**Candidate solvents evaluated:**

| Solvent | Boiling Point | Stability in H₂-rich | Si-compound solubility | Verdict |
|---------|--------------|----------------------|----------------------|---------|
| H₂O | 100°C | Reacts with Si-H bonds | Poor for silanes | ❌ Scarce anyway |
| NH₃ | -33.4°C | Excellent | Good (forms silazanes) | ⚠️ Gas at 10°C, need pressure |
| H₂S | -60.7°C | Excellent | Good (forms Si-S bonds) | ⚠️ Gas at 10°C |
| NH₄SH | ~120°C (decomp) | Excellent | Excellent | ✅ **Optimal** |
| SiH₄ | -111.9°C | Excellent | Homogeneous | ❌ Far too volatile |
| Short siloxanes | >100°C | Fair | Excellent | ⚠️ Too viscous |

### 3.2 The Mist Composition

The mist is **ammonium hydrosulfide (NH₄SH) dissolved in liquid ammonia with trace silanes**:

```
Primary solvent:  NH₃(l)           (liquid ammonia, 60-70%)
Dissolved salts:  NH₄SH            (ammonium hydrosulfide, 15-25%)
                  (NH₄)₂S          (ammonium sulfide, 5-10%)
Trace components: SiH₄, Si₂H₆      (silanes, 1-5%)
                  H₂S(g)           (hydrogen sulfide, 1-3%)
                  N₂(g)            (nitrogen, trace)
                  PH₃              (phosphine, <1%)
```

**Phase behavior at >10°C:**
- Total atmospheric pressure: ~8-12 atm (to keep NH₃ liquid)
- NH₃ partial pressure: ~6-8 atm
- Mist droplets form when NH₄SH-saturated NH₃ vapor condenses on nucleation sites
- Droplet size: 1-50 μm (visible mist)

### 3.3 Why This Works Biochemically

1. **NH₃ is an excellent H-bond donor/acceptor** — analogous to water in carbon biochemistry
2. **NH₄SH provides S²⁻ and HS⁻ nucleophiles** — sulfur analogues of OH⁻ in water
3. **Dissolved silanes (SiH₄) provide the silicon feedstock** for biosynthesis
4. **The NH₃/NH₄⁺ buffer system** maintains pH homeostasis (~pKa ≈ 9.5 in NH₃)
5. **Sulfur-rich environment stabilizes Si-S bonds** in biomolecules

## 4. Atmospheric Composition

| Gas | Volume % | Role |
|-----|----------|------|
| H₂ | 45% | Reducing agent, energy source |
| N₂ | 25% | Inert diluent, N-source |
| NH₃ | 18% | Solvent precursor, N-source |
| H₂S | 7% | S-source, energy |
| SiH₄ | 3% | Si-source for biosynthesis |
| CH₄ | 1.5% | Trace C-source |
| PH₃ | 0.3% | P-source |
| Ar | 0.2% | Inert |

**Surface temperature:** 15-35°C (tropical to warm-temperate equivalent)
**Surface pressure:** 8-12 atm
**UV shielding:** H₂S and NH₃ haze layers provide UV protection

## 5. Geochemical Cycles

### Silicon Cycle
```
Lithosphere (silicates) → weathering by NH₄SH → SiH₄(g) → atmosphere
    → dissolution in NH₃ mist → biosilicon fixation → biogenic silica/silazanes
    → sedimentation → subduction → metamorphic recycling
```

### Sulfur Cycle
```
H₂S atmosphere → NH₄SH mist → biological S-fixation → S-proteins
    → sulfate minerals (rare, given low O₂) → volcanic recycling → H₂S
```

### Nitrogen Cycle
```
N₂ atmosphere → biological nitrogen fixation (FeMo-cofactor analogue?)
    → NH₃/NH₄⁺ → amino groups in Si-amino acids → decomposition → N₂
```

## 6. Comparison with Known Exoplanet Chemistry

This world resembles:
- A **warm Titan** (Titan has CH₄/N₂ atmosphere at 94 K; this is NH₃/H₂ at 288-308 K)
- **Super-Earth "Hycean" planets** with H₂-rich atmospheres
- Theoretical **"ammonia worlds"** at the inner edge of the habitable zone

### DFT Predictions Required:
- Si-H bond dissociation energy in NH₃ solvent
- Si-N vs Si-O vs Si-S bond stability in NH₄SH medium
- Solvation free energy of silaglycine in liquid NH₃
- Band structure of polysilazane polymers for membrane design
