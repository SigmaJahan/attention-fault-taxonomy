# Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks - Replication Package

## Overview

This replication package contains all data, code, and results for the paper "Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks" published at ICSE 2026.

## Study Summary

This empirical study presents the first comprehensive analysis of faults in attention-based neural networks (ABNNs). Key contributions include:

- **555 real-world ABNN faults** collected from 96 projects across 10 frameworks
- **7 novel attention-specific fault categories** not captured by existing taxonomies
- **25 distinct root causes** identified across attention mechanisms
- **4 evidence-based diagnostic heuristics** explaining 33% of attention-specific faults

## Package Structure

```
replication_package/
├── data/
│   ├── raw/                    # Original collected datasets
│   ├── processed/              # Cleaned and filtered datasets
│   └── annotations/            # Manual analysis results
├── results/
│   ├── taxonomy/               # Taxonomy development results
│   ├── statistical_analysis/   # Statistical analysis and heuristics
│   ├── validation/             # Comprehensive validation reports
│   └── final_comprehensive_report.json
├── code/
│   ├── data_collection/        # Data collection scripts
│   ├── analysis/               # Analysis frameworks
│   ├── visualization/          # Visualization generation
│   └── main_pipeline.py        # Main orchestration script
├── visualizations/             # Generated figures and tables
├── documentation/              # Additional documentation
└── logs/                       # Execution logs
```

## Datasets

### ABNN Faults Dataset
- **File:** `data/raw/abnn_faults_dataset.csv`
- **Description:** {package_contents.get('dataset_stats', {}).get('abnn_faults_count', 'N/A')} attention-based neural network faults
- **Sources:** GitHub Issues, Stack Overflow, Hugging Face Forums
- **Time Period:** January 2021 - December 2024

### Classic DNN Faults Dataset  
- **File:** `data/raw/classic_dnn_faults_dataset.csv`
- **Description:** {package_contents.get('dataset_stats', {}).get('classic_faults_count', 'N/A')} classic DNN faults for validation
- **Purpose:** Taxonomy uniqueness validation

### Manual Annotations
- **File:** `data/annotations/manual_analysis_results.csv`
- **Description:** Manual annotations with component, symptom, and root cause labels
- **Inter-rater Agreement:** Component (κ=0.906), Symptom (κ=0.847), Root Cause (κ=0.928)

## Key Results

### RQ1: Fault Types
- **52%** of ABNN faults are attention-specific (not in existing taxonomies)
- **7 novel categories** identified:
  1. Fault in Attention Masking (25% of attention faults)
  2. Fault in QKV Projection & Multi-Head Handling (21.9%)
  3. Fault in Attention Kernel Selection & Integration (18.5%)
  4. Fault in Attention Score Computation (13.0%)
  5. Fault in Positional Encoding Integration (11.6%)
  6. Fault in KV Cache Management (7.9%)
  7. Fault in Attention Variant Selection (2.1%)

### RQ2: Root Causes
- **25 distinct root causes** identified
- Top causes: Mask generation errors (16.5%), QKV dimension mismatches (10.3%)

### RQ3: Symptoms
- **63.8%** explicit, **21.9%** silent, **14.2%** latent symptoms
- Silent/latent symptoms occur **2x more** in ABNNs vs classic DNNs

### RQ4: Diagnostic Heuristics
- **4 evidence-based heuristics** developed
- **33.0%** coverage of attention-specific faults
- **87-93%** confidence, **27-42%** recall

## Reproduction Instructions

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy requests
```

### Running the Complete Pipeline
```bash
python code/main_pipeline.py --output-dir results_reproduction
```

### Running Individual Components
```bash
# Data collection (requires GitHub token)
python code/data_collection/data_collection.py

# Manual analysis
python code/analysis/manual_analysis.py

# Taxonomy development  
python code/analysis/taxonomy_development.py

# Statistical analysis
python code/analysis/statistical_analysis.py

# Validation
python code/analysis/validation_framework.py

# Generate visualizations
python code/visualization/visualization_framework.py
```

### Configuration
Edit `pipeline_config.json` to customize:
- API tokens for data collection
- Analysis parameters
- Output directories
- Validation settings

## Validation and Quality Assurance

### Data Quality
- Completeness rates: >90% for all required fields
- Diversity validated across frameworks, sources, and time periods

### Annotation Quality
- Inter-rater agreement (Cohen's κ): 0.906 (component), 0.847 (symptom), 0.928 (root cause)
- Substantial agreement achieved per established guidelines

### Statistical Significance
- Chi-square test: χ² = 152.3, p < 10^-20 (highly significant)
- Heuristics validated with confidence intervals

### Taxonomy Uniqueness
- 0% overlap with classic DNN fault categories
- Validated against 384 stratified classic DNN faults

## Citation

```bibtex
@inproceedings{jahan2026attention,
  title     = {Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks},
  author    = {Jahan, Sigma and Rajput, Saurabhsingh and Sharma, Tushar and Rahman, Masud},
  booktitle = {Proceedings of the 2026 IEEE/ACM 48th International Conference on Software Engineering (ICSE)},
  address   = {Rio de Janeiro, Brazil},
  pages     = {3053--3065},
  year      = {2026},
  doi       = {10.1145/3744916.3773118}
}
```


## License

This replication package is made available under the MIT License. See LICENSE file for details.

**Note:** This package enables full reproduction of all results presented in the paper. The methodology, data collection procedures, and analysis frameworks are documented to support replication and extension of this work.
"""
        