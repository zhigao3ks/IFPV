# IFPV: An Integrated Multi-Agent Framework for Generative Operational Planning and High-Fidelity Plan Verification



## Overview

Modern battlefield environments are characterized by high dynamics, strong adversarial interactions, and tightly coupled physical, temporal, and resource constraints. Existing automated planning methods often suffer from **generation infeasibility**, while traditional rule-based simulation systems frequently exhibit **verification insufficiency** when evaluating candidate operational plans under dynamic confrontation.

To address these challenges, we propose **IFPV**, an integrated multi-agent framework that unifies:

* **Generative operational planning**
* **Adversarial cognitive simulation**
* **Trajectory-level world modeling**
* **High-fidelity quantitative plan verification**

The framework consists of two tightly coupled modules:

* **MPHA (Multi-Perspective Hierarchical Agents)**
  Responsible for transforming commander intent into executable multi-platform tactical action sequences.

* **ACSE (Adversarial Cognitive Simulation Engine)**
  Responsible for high-fidelity adversarial verification using a customized world model and entity-aware trajectory prediction.

---

## Framework

The overall architecture of IFPV is shown below.

![IFPV Framework](figures/system_pipeline.png)

The complete workflow includes:

1. Commander intent parsing
2. Scenario construction
3. Pathfinder route exploration
4. Tactical analysis
5. Multi-agent plan generation
6. World-model-based adversarial verification
7. Simulation visualization and quantitative evaluation

---

## Representative Tactical Trajectory Comparison

IFPV generates tactically coordinated plans that avoid naive direct penetration and instead perform strategic diversion and coordinated suppression.

![Trajectory Comparison](figures/mpha_ablation_trajs.png)

Compared with conventional baselines, IFPV demonstrates stronger tactical awareness by actively allocating decoy platforms to attract opponent attention and creating safer attack windows for mission-critical units.

---

## World Model Performance

Entity-Value-Aware Weighted Loss (EVA-Loss) significantly improves trajectory prediction accuracy of mission-critical entities.

![World Model Performance](figures/loss.png)

Compared with the native cross-entropy objective, EVA-Loss substantially reduces both:

* Average Displacement Error (ADE)
* Final Displacement Error (FDE)

---

## Experimental Results

Extensive experiments in the **Asymmetric Combat Tactic Simulator (ACTS)** demonstrate that IFPV:

* improves **mission success rate by 19.4%**
* reduces **average operational cost by 41.7%**
* improves **suppression rate by 31.8%** compared with traditional rule-based verification

---


## License

This project is released for academic research purposes only.
