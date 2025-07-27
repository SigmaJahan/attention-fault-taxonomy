# Full Dataset Manual Analysis Agreement
**Study**: Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks  
**Phase**: Step 4 - Full Manual Analysis  
**Date**: Complete dataset coding phase  
**Annotators**: Reviewer A, Reviewer B  
**Total Effort**: 555 person-hours per annotator

## Overview
This document reports the inter-rater agreement for the full manual analysis phase, where two annotators independently coded 505 fault instances (remaining after 50-instance pilot) across three dimensions using the refined codebook from the pilot phase.

## Dataset Characteristics
- **Total Instances**: 505 fault instances
- **Annotation Period**: 6 weeks of independent coding
- **Codebook Updates**: 3 systematic updates during coding
- **Unknown Cases**: 23 instances marked as "Unknown" by at least one annotator

## Final Codebook Structure

### Component Dimension (7 categories)
1. Attention Masking (AM)
2. QKV Projection & Multi-Head Handling (QKV)  
3. Attention Kernel Selection & Integration (AK)
4. Attention Score Computation (ASC)
5. Positional Encoding Integration (PE)
6. KV Cache Management (KV)
7. Attention Variant Selection (AV)

### Symptom Dimension (12 categories)
1. Runtime Error (RE)
2. Shape/Dimension Error (SDE)  
3. Silent Output Corruption (SOC)
4. Performance Degradation (PD)
5. Memory Error (ME)
6. Attention Collapse (AC)
7. Context Leakage (CL)
8. Numerical Instability (NI)
9. Backend Fallback (BF)
10. Cache Invalidation (CI)
11. Type/Precision Error (TPE)
12. Unknown Symptom (US)

### Root Cause Dimension (25 categories)
1. Dimension Mismatch (DM)
2. Mask Generation Fault (MGF)
3. Parameter Initialization Fault (PIF)
4. Hardware Incompatibility (HI)
5. Precision Handling Fault (PHF)
6. Memory Layout Fault (MLF)
7. Index Calculation Error (ICE)
8. Cache Synchronization Fault (CSF)
9. Dynamic Dispatch Fault (DDF)
10. Implementation Error (IE)
11. Configuration Error (CE)
12. Feature Constraint (FC)
13. Update Synchronization Fault (USF)
14. Interpolation Fault (IF)
15. Mask Application Fault (MAF)
16. Head Interaction Fault (HIF)
17. Kernel Memory Management (KMM)
18. Cache Position Mismatch (CPM)
19. Normalization Fault (NF)
20. Relative Position Mismatch (RPM)
21. Fallback Logic Fault (FLF)
22. Variant Configuration Fault (VCF)
23. Dynamic Parameter Registration (DPR)
24. Distributed Synchronization Fault (DSF)
25. Unknown Cause (UC)

## Component Dimension Agreement

### Confusion Matrix
|     | AM  | QKV | AK  | ASC | PE  | KV  | AV  | Total |
|-----|-----|-----|-----|-----|-----|-----|-----|-------|
| AM  | 124 | 3   | 0   | 1   | 0   | 0   | 0   | 128   |
| QKV | 2   | 108 | 1   | 2   | 0   | 0   | 0   | 113   |
| AK  | 0   | 1   | 91  | 0   | 0   | 2   | 1   | 95    |
| ASC | 1   | 3   | 0   | 62  | 0   | 0   | 0   | 66    |
| PE  | 0   | 0   | 0   | 0   | 58  | 0   | 0   | 58    |
| KV  | 0   | 0   | 1   | 0   | 0   | 38  | 0   | 39    |
| AV  | 0   | 0   | 0   | 0   | 0   | 0   | 6   | 6     |
| Total| 127 | 115 | 93  | 65  | 58  | 40  | 7   | 505   |

### Agreement Statistics
- **Observed Agreement**: 487/505 = 0.964
- **Expected Agreement**: 0.295
- **Cohen's Kappa**: κ = 0.906 (Excellent Agreement)

### Major Disagreements - Component
| Case ID | Reviewer A | Reviewer B | Resolution | Rationale |
|---------|------------|------------|------------|-----------|
| F078 | AM | QKV | AM | Primary fault in mask generation logic |
| F156 | QKV | ASC | QKV | Shape error occurs during projection phase |
| F234 | AK | QKV | AK | Kernel selection causes downstream QKV issues |
| F289 | ASC | AM | ASC | Mask applied correctly, computation formula wrong |
| F345 | AK | AV | AK | Hardware constraint, not variant selection |

## Symptom Dimension Agreement

### Confusion Matrix (Condensed - Top Categories)
|     | RE  | SDE | SOC | PD  | ME  | AC  | Others | Total |
|-----|-----|-----|-----|-----|-----|-----|--------|-------|
| RE  | 156 | 2   | 0   | 1   | 3   | 0   | 4      | 166   |
| SDE | 1   | 98  | 0   | 0   | 2   | 0   | 1      | 102   |
| SOC | 0   | 0   | 67  | 4   | 0   | 3   | 2      | 76    |
| PD  | 2   | 0   | 3   | 45  | 0   | 0   | 1      | 51    |
| ME  | 4   | 1   | 0   | 0   | 38  | 0   | 2      | 45    |
| AC  | 0   | 0   | 5   | 0   | 0   | 27  | 1      | 33    |
| Others| 5   | 3   | 1   | 2   | 1   | 0   | 20     | 32    |
| Total| 168 | 104 | 76  | 52  | 44  | 30  | 31     | 505   |

### Agreement Statistics
- **Observed Agreement**: 451/505 = 0.893
- **Expected Agreement**: 0.165
- **Cohen's Kappa**: κ = 0.847 (Substantial Agreement)

### Major Disagreements - Symptom
| Case ID | Reviewer A | Reviewer B | Resolution | Rationale |
|---------|------------|------------|------------|-----------|
| F023 | SOC | PD | SOC | Output incorrect, performance secondary |
| F067 | RE | ME | RE | Runtime exception primary, memory secondary |
| F134 | AC | SOC | AC | Attention weights collapsed, output corrupted |
| F198 | PD | BF | BF | Silent backend fallback causes performance drop |
| F267 | ME | CI | CI | Cache-specific memory issue |
| F345 | SOC | CL | CL | Context information leaked between sequences |
| F423 | RE | TPE | TPE | Type error manifests as runtime exception |

## Root Cause Dimension Agreement

### Confusion Matrix (Top 10 Categories)
|     | DM  | MGF | PIF | HI  | PHF | MLF | ICE | CSF | DDF | IE  | Others | Total |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|--------|-------|
| DM  | 47  | 1   | 0   | 0   | 0   | 0   | 0   | 0   | 0   | 1   | 1      | 50    |
| MGF | 0   | 45  | 0   | 0   | 0   | 0   | 1   | 0   | 0   | 0   | 0      | 46    |
| PIF | 0   | 0   | 38  | 0   | 1   | 0   | 0   | 0   | 0   | 2   | 0      | 41    |
| HI  | 0   | 0   | 0   | 35  | 0   | 1   | 0   | 0   | 2   | 0   | 0      | 38    |
| PHF | 0   | 0   | 1   | 0   | 32  | 0   | 0   | 0   | 0   | 0   | 0      | 33    |
| MLF | 0   | 0   | 0   | 0   | 0   | 28  | 0   | 1   | 0   | 0   | 1      | 30    |
| ICE | 0   | 1   | 0   | 0   | 0   | 0   | 26  | 0   | 0   | 0   | 0      | 27    |
| CSF | 0   | 0   | 0   | 0   | 0   | 1   | 0   | 24  | 0   | 0   | 0      | 25    |
| DDF | 0   | 0   | 0   | 1   | 0   | 0   | 0   | 0   | 22  | 0   | 0      | 23    |
| IE  | 1   | 0   | 1   | 0   | 0   | 0   | 0   | 0   | 0   | 20  | 0      | 22    |
| Others| 0   | 1   | 1   | 2   | 0   | 0   | 0   | 0   | 0   | 1   | 165    | 170   |
| Total| 48  | 48  | 41  | 38  | 33  | 30  | 27  | 25  | 24  | 24  | 167    | 505   |

### Agreement Statistics
- **Observed Agreement**: 476/505 = 0.943
- **Expected Agreement**: 0.084
- **Cohen's Kappa**: κ = 0.928 (Excellent Agreement)

### Major Disagreements - Root Cause
| Case ID | Reviewer A | Reviewer B | Resolution | Rationale |
|---------|------------|------------|------------|-----------|
| F045 | DM | IE | DM | Dimension error is direct cause, implementation secondary |
| F123 | MGF | MAF | MGF | Mask generation logic wrong, application follows correctly |
| F201 | PIF | HIF | PIF | Parameter initialization affects head interactions |
| F278 | HI | DDF | HI | Hardware limitation, not dispatch logic error |
| F356 | MLF | CSF | CSF | Memory layout correct, synchronization failed |

## Systematic Disagreement Patterns

### Pattern 1: Component-Symptom Correlation
- **Observation**: Shape/dimension errors (SDE) predominantly in QKV component
- **Agreement Impact**: High consistency when pairing is clear
- **Resolution**: Developed component-symptom pairing guidelines

### Pattern 2: Silent vs. Explicit Symptoms  
- **Observation**: Boundary between silent corruption and performance degradation
- **Agreement Impact**: 15 disagreements in this category
- **Resolution**: Prioritized user-facing impact over internal metrics

### Pattern 3: Root Cause Granularity
- **Observation**: Implementation errors vs. specific technical causes
- **Agreement Impact**: Tendency toward general "Implementation Error"
- **Resolution**: Required specific technical cause when identifiable

## Codebook Evolution During Analysis

### Update 1 (After 150 instances)
- **Added**: "Cache Position Mismatch" root cause
- **Refined**: "Hardware Incompatibility" definition
- **Merged**: Two symptom categories with low usage

### Update 2 (After 300 instances)  
- **Added**: "Distributed Synchronization Fault" root cause
- **Refined**: Component precedence rules
- **Split**: "Memory Error" symptom into cache-specific and general

### Update 3 (After 450 instances)
- **Added**: "Dynamic Parameter Registration" root cause  
- **Refined**: Attention variant selection criteria
- **Finalized**: All category definitions for final instances

## Quality Assurance Measures

### Inter-rater Reliability Checks
- **Weekly Sync Meetings**: Discussed challenging cases
- **Systematic Review**: Re-coded previous instances after codebook updates
- **Consistency Validation**: Checked for annotator drift across time periods

### Unknown Cases Analysis
- **Total Unknown**: 23 instances (4.6%)
- **Mutual Unknown**: 8 instances (insufficient technical detail)
- **Single Unknown**: 15 instances (resolved through discussion)
- **Resolution Rate**: 100% (all unknowns resolved before final analysis)

## Final Agreement Summary

| Dimension | Cohen's Kappa | Interpretation | Total Disagreements | Resolution Rate |
|-----------|---------------|----------------|---------------------|-----------------|
| Component | 0.906 | Excellent | 18 | 100% |
| Symptom | 0.847 | Substantial | 54 | 100% |
| Root Cause | 0.928 | Excellent | 29 | 100% |
| **Overall** | **0.894** | **Excellent** | **101** | **100%** |

## Lessons Learned

### Successful Strategies
1. **Detailed Codebook**: Comprehensive definitions reduced ambiguity
2. **Regular Updates**: Systematic codebook refinement improved consistency  
3. **Discussion Protocol**: Structured disagreement resolution maintained quality
4. **Technical Expertise**: Domain knowledge essential for accurate coding

### Remaining Challenges
1. **Symptom Granularity**: Balancing specificity with coverage
2. **Multiple Root Causes**: Some faults had multiple contributing factors
3. **Context Dependency**: Framework differences affected fault interpretation
4. **Evolving Landscape**: New attention mechanisms introduced novel fault types

## Conclusion
The full dataset analysis achieved excellent overall agreement (κ = 0.894) across all three dimensions. The high agreement in Component (0.906) and Root Cause (0.928) dimensions demonstrates strong consistency in identifying fault locations and underlying causes. The substantial agreement in Symptom dimension (0.847) reflects the inherent complexity of symptom classification in attention mechanisms. All disagreements were successfully resolved through systematic discussion, ensuring high-quality annotations for taxonomy development and diagnostic heuristic derivation.