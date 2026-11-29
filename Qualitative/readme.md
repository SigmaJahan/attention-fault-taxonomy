# ABNN Taxonomy
**Study**: Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks

## Overview
This replication package contains all inter-rater agreement analyses conducted throughout the study. Each document provides detailed agreement calculations, disagreement resolution records, and validation metrics that support the reliability and validity of the research findings.

## Document Structure

### 1. Fault-Relevance Filtering Agreement Analysis
**File**: `agreement_fault_relevance_filtering.md`  
**Phase**: Step 2 - Fault-Relevance Filtering  
**Agreement Score**: Cohen's κ = 0.93 (Excellent)  
**Sample Size**: 812 artifacts → 773 retained  
**Content**:
- Agreement matrix for INCLUDE/EXCLUDE decisions
- 20 disagreement cases with detailed resolution records
- Quality metrics and validation statistics

### 2. Content Sufficiency Filtering Agreement Analysis  
**File**: `agreement_content_sufficiency_filtering.md`  
**Phase**: Step 3 - Content Sufficiency Filtering  
**Agreement Score**: 97.3% raw agreement (Cohen's κ not calculated)  
**Sample Size**: 773 artifacts → 555 retained  
**Content**:
- Automated screening results
- Manual review agreement matrix
- 21 disagreement cases with resolution rationale
- Final dataset quality characteristics

### 3. Manual Analysis Pilot Phase Agreement
**File**: `agreement_pilot_analysis.md`  
**Phase**: Step 4 - Pilot Manual Analysis  
**Agreement Score**: Cohen's κ = 0.88 (Substantial)  
**Sample Size**: 50 fault instances (stratified sample)  
**Content**:
- Initial codebook development process
- Agreement matrices for all three dimensions (Component, Symptom, Root Cause)
- Major disagreement cases and codebook refinements
- Lessons learned for full dataset analysis

### 4. Full Dataset Manual Analysis Agreement
**File**: `agreement_full_manual_analysis.md`  
**Phase**: Step 4 - Full Manual Analysis  
**Agreement Scores**: 
- Component: κ = 0.906 (Excellent)
- Symptom: κ = 0.847 (Substantial)  
- Root Cause: κ = 0.928 (Excellent)
**Sample Size**: 505 fault instances (remaining after pilot)  
**Content**:
- Complete confusion matrices for all three dimensions
- Systematic disagreement pattern analysis
- Codebook evolution during analysis
- Quality assurance measures and validation

### 5. Taxonomy Development Agreement Analysis
**File**: `agreement_taxonomy_development.md`  
**Phase**: Step 5 - Taxonomy Development  
**Agreement Score**: Cohen's κ = 0.91 (Excellent)  
**Sample Size**: 555 fault instances organized into taxonomy  
**Content**:
- Independent taxonomy structure proposals
- Parent category assignment agreement matrix
- Subcategory alignment process
- Final taxonomy structure with validation metrics

### 6. Taxonomy Uniqueness Validation Agreement
**File**: `agreement_taxonomy_uniqueness_validation.md`  
**Phase**: External Validation  
**Agreement Score**: Cohen's κ = 0.92 (Excellent)  
**Sample Size**: 384 classic DNN faults (stratified sample)  
**Content**:
- Validation methodology and sample characteristics
- Agreement matrix for attention-specific category matching
- Detailed analysis of boundary cases and hybrid architectures
- Discriminant validity evidence

## Summary Statistics

### Agreement Score Distribution
| Analysis Phase | Cohen's Kappa | Interpretation | Sample Size |
|---------------|---------------|----------------|-------------|
| Fault-Relevance Filtering | 0.93 | Excellent | 812 |
| Content Sufficiency Filtering | N/A* | High (97.3%) | 773 |
| Pilot Manual Analysis | 0.88 | Substantial | 50 |
| Full Manual Analysis - Component | 0.906 | Excellent | 505 |
| Full Manual Analysis - Symptom | 0.847 | Substantial | 505 |
| Full Manual Analysis - Root Cause | 0.928 | Excellent | 505 |
| Taxonomy Development | 0.91 | Excellent | 555 |
| Uniqueness Validation | 0.92 | Excellent | 384 |

*Raw agreement percentage reported instead of Cohen's κ

### Overall Quality Metrics
- **Mean Cohen's Kappa**: 0.903 (Excellent)
- **Range**: 0.847 - 0.928
- **All scores above 0.80**: Substantial to Excellent agreement
- **Total disagreements resolved**: 100%
- **Annotation effort**: ~1,110 person-hours total

## Methodological Strengths

### Systematic Validation
1. **Multiple Validation Points**: Agreement measured at every critical decision phase
2. **Independent Annotation**: All initial coding performed independently
3. **Structured Resolution**: Systematic disagreement resolution protocols
4. **External Validation**: Taxonomy tested against different data (classic DNNs)

### Quality Assurance
1. **Predefined Guidelines**: Comprehensive checklists and coding guidelines
2. **Regular Calibration**: Weekly sync meetings and consistency checks
3. **Codebook Evolution**: Systematic updates with retrospective validation
4. **Expert Annotators**: Both annotators had 4+ years domain experience

### Reliability Evidence
1. **High Consistency**: All κ values exceed substantial agreement threshold
2. **Stable Performance**: Agreement maintained across different phases
3. **Boundary Case Handling**: Clear protocols for challenging classifications
4. **Complete Resolution**: 100% disagreement resolution rate

## Usage Instructions

### For Replication Studies
1. **Review all agreement documents** to understand annotation protocols
2. **Apply same guidelines** for consistency with original study
3. **Use provided checklists** from individual analysis documents
4. **Follow resolution protocols** for handling disagreements

### For Extension Studies
1. **Adapt methodology** while maintaining core validation principles
2. **Maintain minimum κ ≥ 0.80** for substantial agreement
3. **Document all refinements** to existing categories or guidelines
4. **Validate extensions** using similar external validation approaches

### For Meta-Analysis
1. **Extract agreement statistics** from summary tables in each document
2. **Consider sample sizes** when comparing across studies
3. **Account for methodological variations** in agreement calculation
4. **Reference specific validation approaches** used

## File Organization

```
agreement_analysis/
├── agreement_fault_relevance_filtering.md
├── agreement_content_sufficiency_filtering.md  
├── agreement_pilot_analysis.md
├── agreement_full_manual_analysis.md
├── agreement_taxonomy_development.md
├── agreement_taxonomy_uniqueness_validation.md
└── replication_package_index.md (this file)
```

## Citation
When using these materials, please cite the original study:
> Sigma Jahan, Saurabhsingh Rajput, Tushar Sharma, and Masud Rahman. "Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks." In Proceedings of the 2026 IEEE/ACM 48th International Conference on Software Engineering (ICSE), pp. 3053-3065, 2026. https://doi.org/10.1145/3744916.3773118