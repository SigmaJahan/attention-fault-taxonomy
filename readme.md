# Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks

\[**Published at ICSE 2026**] DOI: [10.1145/3744916.3773118](https://doi.org/10.1145/3744916.3773118)

This repository contains the complete artifact and replication package for the ICSE 2026 paper:
**"Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks"**

---

## Project Overview

Modern AI systems, including LLMs like ChatGPT and Gemini, depend on attention mechanisms. However, reliability failures in these architectures are often poorly understood and inadequately addressed by existing taxonomies. Our study provides the first systematic taxonomy of faults in attention-based neural networks (ABNNs), based on empirical analysis of 555 real-world faults from 96 projects and 10 frameworks.

<p align="center">
  <img src="figures/study-workflow.png" alt="Study workflow from data collection through manual analysis, taxonomy development and validation">
  <br>
  <em>Study workflow. We collected 555 faults, coded them in two rounds, built the taxonomy and validated it on CNN and RNN faults.</em>
</p>

**This repository is intended for both researchers and practitioners. It offers curated datasets, code for analysis and taxonomy development, as well as scripts and validation artifacts for replication and artifact evaluation.**

---

## The Taxonomy

<p align="center">
  <img src="figures/fault-taxonomy.png" alt="Taxonomy of faults in attention-based neural networks, with seven attention-specific categories">
  <br>
  <em>Taxonomy of faults in ABNNs. Colored boxes mark new fault categories and light gray marks existing ones. Click to view at full size.</em>
</p>

<p align="center">
  <img src="figures/fault-distribution.png" alt="Pie chart of all ABNN faults and bar chart of the seven attention-specific categories" width="80%">
  <br>
  <em>Distribution of (a) all faults in ABNNs and (b) attention-specific faults.</em>
</p>

---

## Contents & Directory Structure

```
Fault-Taxonomy-for-Attention-Based-Neural-Networks/
  Code/
    requirements.txt           # Python dependencies
    config.json                # Configuration settings for scripts
    validation_framework.py    # Validation and sanity-check framework
    manual_analysis.py         # Manual qualitative coding/annotation pipeline
    statistical_analysis.py    # Statistical analysis scripts (RQ2/RQ4)
    main_pipeline.py           # Orchestrates the full study pipeline
    data_collection.py         # Script for data crawling and bug collection
    visualization_framework.py # For generating figures and visualizations
    taxonomy_development.py    # Core script for taxonomy coding and analysis
    readme.md                  # Detailed instructions for code reproduction

  Qualitative/
    agreement_full_manual_analysis.md
    agreement_pilot_analysis.md
    agreement_fault_relevance.md
    agreement_taxonomy_uniqueness.md
    Manual_Analysis.xlsx
    agreement_taxonomy_development.md
    agreement_analysis_summary.md
    agreement_content_sufficiency.md
    readme.md                  # Guide to inter-rater agreement & qualitative reliability

ICSE_2026_ABNN.pdf            # Submitted research paper
```

---

## Quick Start

1. **Read the Paper**

   * The main findings, taxonomy, and methodology are in `ICSE_2026_ABNN.pdf` (root).

2. **Replication & Artifact Evaluation**

   * **Code and Data:** Navigate to `./Code/` for all scripts and supporting files.

     * Follow setup and run instructions in `./Code/readme.md`.
   * **Qualitative Reliability:** All manual annotation and inter-rater agreement analyses supporting the taxonomy are documented in `./Qualitative/`.

     * See `./Qualitative/readme.md` for structure and how to interpret agreement files.

3. **Environment Setup**

   * Python 3.9+ is recommended. Install dependencies via:

     ```
     pip install -r ./Code/requirements.txt
     ```
   * Adjust `config.json` as needed to reproduce or extend analyses.

4. **Reproducing Results**

   * Main pipeline: run `main_pipeline.py` to orchestrate end-to-end reproduction.
   * For custom analysis (RQ2, RQ4, taxonomy development), see dedicated scripts and explanations in `./Code/readme.md`.

5. **Artifact Evaluation**

   * All required outputs, analysis checkpoints, and validation artifacts are included.
   * For further information or troubleshooting, see respective `readme.md` files in each folder.

---

## Detailed Subfolder Descriptions

###  Code

* **Purpose:** Scripts for data collection, manual and statistical analysis, taxonomy development, and visualization.
* **Instructions:** Step-by-step usage instructions for running each script and reproducing study results can be found in `./Code/readme.md`.

### Qualitative

* **Purpose:** Reliability and validity assessment of manual annotation and taxonomy development. Includes agreement statistics, consensus-building records, and metrics for qualitative validity.
* **Instructions:** See `./Qualitative/readme.md` for explanations of each file and guidance on how to use these artifacts in your own studies.

---

## Citing This Work

* **Paper Reference:**

  ```
  @inproceedings{jahan2026attention,
    title={Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks},
    author={Jahan, Sigma and Rajput, Saurabhsingh and Sharma, Tushar and Rahman, Masud},
    booktitle={Proceedings of the IEEE/ACM International Conference on Software Engineering (ICSE)},
    address={Rio de Janeiro, Brazil},
    pages={3053--3065},
    year={2026},
    doi={10.1145/3744916.3773118}
  }
  ```
* **Correspondence:** Open an issue on this repository.

---

## License & Acknowledgments

* This replication package and dataset are released under the MIT License (see `LICENSE`). Check the `ICSE_2026_ABNN.pdf` for up-to-date publication and citation information.
* For more information or updates, visit the [ICSE 2026 conference site](https://conf.researchr.org/home/icse-2026).

---

**For any issues, questions, or requests, please consult the individual README files inside each subfolder or contact the authors as listed in the paper.**
