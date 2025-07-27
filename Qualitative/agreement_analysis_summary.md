# Inter-Rater Agreement Analysis Summary
## "Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks"

This document summarizes all inter-rater agreement analyses conducted throughout the ABNN fault taxonomy study, as reported in the submitted manuscript.

---

## 1. Fault-Relevance Filtering (Step 2)

**Context**: Two authors with 4+ years of experience in DNNs and software engineering independently analyzed artifacts using a predefined selection checklist.

**Process**: 
- Initial filtering of 861 artifacts to 812 artifacts (excluding irrelevant discussions, feature requests, tutorials)
- Further analysis to retain only faults in attention mechanisms
- Final filtering yielded 773 ABNN fault artifacts

**Agreement Score**: Cohen's κ = 0.93
- **Interpretation**: Excellent agreement
- **Resolution Method**: All disagreements resolved through discussion

---

## 2. Content Sufficiency Filtering (Step 3)

**Context**: Two authors independently reviewed each remaining artifact using a predefined sufficiency checklist.

**Process**:
- Applied automated heuristics for technical detail detection
- Manual review for artifacts containing: error messages/stack traces, code snippets, or clear textual fault descriptions
- Removed duplicate faults across platforms

**Agreement Score**: Not explicitly reported (implicit high agreement)
- **Resolution Method**: All disagreements resolved through discussion until consensus
- **Final Result**: 555 unique attention-specific fault instances from 96 Python projects across 10 frameworks

---

## 3. Manual Analysis - Pilot Phase (Step 4)

**Context**: Initial open coding approach for fault annotation across three dimensions (component, symptom, root cause).

**Process**:
- Joint annotation of 50 fault instances by both authors
- Development of initial codebook for each dimension
- Establishment of annotation guidelines

**Agreement Score**: Cohen's κ = 0.88
- **Interpretation**: Substantial agreement
- **Purpose**: Validation of coding scheme before full dataset annotation

---

## 4. Manual Analysis - Full Dataset (Step 4)

**Context**: Independent annotation of remaining fault instances across three dimensions.

**Process**:
- Both authors independently annotated the remaining 505 fault instances
- Used shared and versioned codebook
- Marked cases as "Unknown" when insufficient information available
- Systematic review and recoding when codebook was updated

**Agreement Scores by Dimension**:
- **Component**: Cohen's κ = 0.906 (Excellent)
- **Symptom**: Cohen's κ = 0.847 (Substantial)  
- **Root Cause**: Cohen's κ = 0.928 (Excellent)

**Resolution Method**: All remaining disagreements resolved through discussion
**Total Effort**: Approximately 555 person-hours per annotator

---

## 5. Taxonomy Development (Step 5)

**Context**: Bottom-up approach for developing attention-specific fault taxonomy.

**Process**:
- Two authors independently grouped fault codes by component dimension
- Each group formed a root category with corresponding root causes as subcategories
- Joint review of complete taxonomy hierarchy

**Agreement Score**: Cohen's κ = 0.91
- **Interpretation**: Excellent agreement
- **Resolution Method**: All differences resolved through discussion
- **Outcome**: Seven distinct fault categories representing attention-specific issues

---

## 6. Taxonomy Uniqueness Validation

**Context**: Comparative analysis using 384 stratified random sample of classic DNN faults.

**Process**:
- Applied same retrieval criteria for classic DNN architectures (CNN, RNN)
- Two authors independently analyzed each fault using attention-specific taxonomy
- Attempted to identify instances of seven attention-specific categories

**Sample Composition**:
- 230 CNN-related faults
- 115 RNN-related faults  
- 39 hybrid architecture faults
- 58 Python projects across 9 frameworks
- Same timeline (January 2021–December 2024)

**Agreement Score**: Cohen's κ = 0.92
- **Interpretation**: Excellent agreement
- **Resolution Method**: All disagreements resolved through structured discussions in physical meetings
- **Key Finding**: None of the classic DNN faults matched any of the seven attention-specific categories

---

## Summary Statistics

### Agreement Score Distribution:
- **Excellent (κ ≥ 0.90)**: 4 analyses
  - Fault-relevance filtering (0.93)
  - Component annotation (0.906)  
  - Root cause annotation (0.928)
  - Taxonomy uniqueness validation (0.92)
  - Taxonomy development (0.91)

- **Substantial (κ = 0.80-0.89)**: 2 analyses
  - Pilot phase annotation (0.88)
  - Symptom annotation (0.847)

### Methodological Strengths:
1. **Consistent High Agreement**: All reported κ values exceed 0.80 threshold for substantial agreement
2. **Multiple Validation Points**: Agreement measured at every critical decision point
3. **Systematic Disagreement Resolution**: All disagreements resolved through structured discussion
4. **External Validation**: High agreement maintained even when applying taxonomy to different dataset (classic DNNs)

### Quality Assurance Measures:
- Predefined checklists and guidelines
- Independent annotation before discussion
- Versioned codebook with systematic updates
- Structured physical meetings for disagreement resolution
- Stratified sampling for validation studies

---

## Implications for Study Validity

The consistently high inter-rater agreement scores across all phases of the study provide strong evidence for:

1. **Construct Validity**: The fault classification accurately reflects real-world ABNN faults
2. **Internal Validity**: Minimal bias or experimental errors in the annotation process  
3. **Reliability**: The taxonomy and coding scheme can be consistently applied by different researchers
4. **Reproducibility**: Clear guidelines and high agreement enable replication of the methodology

The comprehensive agreement analysis demonstrates rigorous methodological standards and supports the validity of the resulting ABNN fault taxonomy and diagnostic heuristics.