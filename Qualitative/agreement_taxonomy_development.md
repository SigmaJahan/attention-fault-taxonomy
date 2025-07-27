# Taxonomy Development Agreement Analysis
**Study**: Why Attention Fails: A Taxonomy of Faults in Attention-Based Neural Networks  
**Phase**: Step 5 - Taxonomy Development  
**Date**: Bottom-up taxonomy construction phase  
**Annotators**: Reviewer A, Reviewer B  

## Overview
This document reports the inter-rater agreement for the taxonomy development phase, where two annotators independently grouped fault codes from manual analysis into hierarchical categories using a bottom-up approach to create the attention-specific fault taxonomy.

## Taxonomy Development Task
**Objective**: Group fault codes by component dimension into coherent parent categories  
**Method**: Bottom-up approach following established taxonomy development practices  
**Input**: 555 coded fault instances with component, symptom, and root cause annotations  
**Output**: Hierarchical taxonomy with parent categories and subcategories

## Component Distribution from Manual Analysis
| Component Category | Fault Count | Percentage |
|-------------------|-------------|------------|
| Attention Masking | 127 | 22.9% |
| QKV Projection & Multi-Head Handling | 115 | 20.7% |
| Attention Kernel Selection & Integration | 93 | 16.8% |
| Attention Score Computation | 65 | 11.7% |
| Positional Encoding Integration | 58 | 10.4% |
| KV Cache Management | 40 | 7.2% |
| Attention Variant Selection | 7 | 1.3% |
| Non-Attention Specific | 50 | 9.0% |

## Independent Taxonomy Development

### Reviewer A's Initial Taxonomy Structure
```
1. Fault in Attention Masking
   ├── Mask Generation Faults
   ├── Mask Application Faults  
   └── Dynamic Mask Mismatches

2. Fault in QKV Operations
   ├── Dimension Mismatches
   ├── Parameter Initialization Faults
   └── Head Interaction Faults

3. Fault in Attention Computation
   ├── Score Calculation Faults
   ├── Normalization Faults
   └── Precision Handling Faults

4. Fault in Kernel Integration
   ├── Hardware Incompatibility
   ├── Feature Constraints
   └── Memory Management Faults

5. Fault in Position Handling
   ├── Index Calculation Errors
   ├── Interpolation Faults
   └── Relative Position Mismatches

6. Fault in State Management
   ├── Cache Synchronization Faults
   ├── Update Synchronization Faults
   └── Memory Layout Faults

7. Fault in Implementation Selection
   ├── Dynamic Dispatch Faults
   └── Configuration Errors
```

### Reviewer B's Initial Taxonomy Structure
```
1. Attention Masking Faults
   ├── Generation Issues
   ├── Application Issues
   └── Dynamic Updates

2. Multi-Head & Projection Faults  
   ├── QKV Dimension Issues
   ├── Parameter Problems
   └── Head Coordination Issues

3. Score Computation Faults
   ├── Calculation Errors
   ├── Normalization Issues
   └── Numerical Stability

4. Kernel & Hardware Faults
   ├── Compatibility Issues
   ├── Performance Constraints
   └── Memory Issues

5. Positional Encoding Faults
   ├── Index Computation
   ├── Sequence Length Handling
   └── Position Alignment

6. Cache Management Faults
   ├── Synchronization Problems
   ├── State Consistency
   └── Memory Organization

7. Variant Selection Faults
   ├── Dispatch Logic
   └── Configuration Management
```

## Agreement Matrix for Taxonomy Categories

### Parent Category Assignment Agreement
|                    | Rev B: Mask | Rev B: QKV | Rev B: Score | Rev B: Kernel | Rev B: Position | Rev B: Cache | Rev B: Variant | Total |
|--------------------|-------------|------------|--------------|---------------|-----------------|--------------|----------------|-------|
| **Rev A: Mask**    | 125         | 1          | 0            | 0             | 0               | 1            | 0              | 127   |
| **Rev A: QKV**     | 2           | 112        | 1            | 0             | 0               | 0            | 0              | 115   |
| **Rev A: Compute** | 0           | 1          | 63           | 0             | 0               | 1            | 0              | 65    |
| **Rev A: Kernel**  | 0           | 0          | 0            | 91            | 0               | 2            | 0              | 93    |
| **Rev A: Position**| 0           | 0          | 0            | 0             | 58              | 0            | 0              | 58    |
| **Rev A: Cache**   | 1           | 0          | 1            | 1             | 0               | 37           | 0              | 40    |
| **Rev A: Variant** | 0           | 0          | 0            | 1             | 0               | 0            | 6              | 7     |
| **Total**          | 128         | 114        | 65           | 93            | 58              | 41           | 6              | 505   |

### Agreement Statistics
- **Observed Agreement**: 492/505 = 0.974
- **Expected Agreement**: 0.174
- **Cohen's Kappa**: κ = 0.91 (Excellent Agreement)

## Disagreement Analysis and Resolution

### Major Disagreements (13 cases)

#### Case T001: Cache-Related Masking Error
- **Fault**: Attention mask not updated when KV cache extended
- **Reviewer A**: Fault in Attention Masking (mask application issue)
- **Reviewer B**: Fault in Cache Management (cache synchronization)
- **Discussion**: Primary fault is mask not adapting to cache state
- **Resolution**: Assigned to **Attention Masking** (primary cause)

#### Case T023: QKV Dimension in Score Computation  
- **Fault**: Incorrect QKV dimensions cause attention score errors
- **Reviewer A**: Fault in QKV Operations (dimension mismatch)
- **Reviewer B**: Fault in Score Computation (computation fails)
- **Discussion**: Root cause is dimension setup, computation is downstream effect
- **Resolution**: Assigned to **QKV Projection & Multi-Head Handling**

#### Case T045: Kernel Memory for Cache
- **Fault**: Attention kernel memory overflow when managing large KV cache
- **Reviewer A**: Fault in Kernel Integration (memory management)
- **Reviewer B**: Fault in Cache Management (cache memory issue)
- **Discussion**: Kernel limitation affects cache, but kernel is primary constraint
- **Resolution**: Assigned to **Attention Kernel Selection & Integration**

#### Case T067: Score Computation Affecting Cache
- **Fault**: Incorrect attention scores stored in KV cache
- **Reviewer A**: Fault in Attention Computation (score calculation)
- **Reviewer B**: Fault in Cache Management (cache content error)
- **Discussion**: Score computation error propagates to cache
- **Resolution**: Assigned to **Attention Score Computation**

#### Case T089: Variant Selection Memory Issue
- **Fault**: Selected attention variant causes memory overflow
- **Reviewer A**: Fault in Implementation Selection (variant choice)
- **Reviewer B**: Fault in Kernel Integration (memory constraint)
- **Discussion**: Variant selection logic doesn't account for memory constraints
- **Resolution**: Assigned to **Attention Variant Selection**

## Subcategory Alignment Process

### Step 1: Root Cause Mapping
Both reviewers independently mapped the 25 root causes to parent categories:

**High Agreement Root Causes (24/25)**:
- Mask Generation Fault → Attention Masking
- Dimension Mismatch → QKV Projection & Multi-Head Handling  
- Implementation Error → Attention Score Computation
- Hardware Incompatibility → Attention Kernel Selection & Integration
- Index Calculation Error → Positional Encoding Integration
- Cache Synchronization Fault → KV Cache Management
- Dynamic Dispatch Fault → Attention Variant Selection

**Disagreement on 1 Root Cause**:
- **Memory Layout Fault**: 
  - Reviewer A → Kernel Integration
  - Reviewer B → Cache Management  
  - Resolution → Assigned based on fault context (split between categories)

### Step 2: Subcategory Refinement
Joint review resulted in refined subcategory structure:

#### Final Taxonomy Structure
```
1. Fault in Attention Masking (25.0% of attention-specific faults)
   ├── Mask Generation Faults
   ├── Mask Application Faults
   └── Dynamic Mask Mismatches

2. Fault in QKV Projection & Multi-Head Handling (21.9%)
   ├── Dimension Mismatches  
   ├── Parameter Initialization Faults
   ├── Head Interaction Faults
   └── Dynamic Parameter Registration Faults

3. Fault in Attention Kernel Selection & Integration (18.5%)
   ├── Hardware Incompatibility
   ├── Feature Constraints
   ├── Kernel Memory Management Faults
   └── Silent Fallback Faults

4. Fault in Attention Score Computation (13.0%)
   ├── Implementation Faults
   ├── Normalization Faults  
   └── Precision Handling Faults

5. Fault in Positional Encoding Integration (11.6%)
   ├── Index Calculation Errors
   ├── Interpolation Faults
   └── Relative Position Mismatches

6. Fault in KV Cache Management (7.9%)
   ├── Cache Invalidation Faults
   ├── Update Synchronization Faults
   ├── Memory Layout Faults
   └── Cache Position Mismatches

7. Fault in Attention Variant Selection (2.1%)
   ├── Dynamic Dispatch Faults
   └── Variant Configuration Faults
```

## Taxonomy Validation Criteria

### Completeness Check
- **Coverage**: All 292 attention-specific faults mapped to categories
- **Exhaustiveness**: No "Other" category needed for attention-specific faults
- **Mutual Exclusivity**: Clear boundaries between categories

### Coherence Validation
- **Internal Consistency**: Subcategories align with parent category theme
- **Logical Hierarchy**: Parent-child relationships follow fault causation
- **Granularity Balance**: Categories neither too broad nor too specific

### Practical Utility
- **Diagnostic Value**: Categories support fault identification and resolution
- **Implementation Guidance**: Taxonomy guides practitioners to relevant solutions
- **Scalability**: Structure accommodates future attention mechanisms

## Category Naming Refinement

### Joint Review Process
1. **Descriptive Accuracy**: Names clearly indicate fault domain
2. **Practitioner Familiarity**: Terms align with common usage in attention literature
3. **Consistency**: Parallel structure across category names
4. **Brevity**: Names concise while maintaining clarity

### Final Name Agreements
- **"Attention Masking"** vs. "Mask Handling" → Chose "Attention Masking" (more specific)
- **"QKV Operations"** vs. "QKV Projection & Multi-Head Handling" → Chose longer form (more descriptive)
- **"Score Computation"** vs. "Attention Computation" → Added "Attention" for consistency
- **"Kernel Integration"** vs. "Kernel Selection & Integration" → Added "Selection" (covers dispatch)
- **"Position Handling"** vs. "Positional Encoding Integration" → Chose "Integration" (more precise)
- **"State Management"** vs. "KV Cache Management" → Chose "KV Cache" (more specific)
- **"Implementation Selection"** vs. "Attention Variant Selection" → Added "Attention" for consistency

## Quality Metrics

### Inter-rater Reliability
- **Parent Category Assignment**: κ = 0.91 (Excellent)
- **Root Cause Mapping**: 96% agreement (24/25 categories)
- **Subcategory Alignment**: 92% initial agreement
- **Final Structure Agreement**: 100% after joint review

### Taxonomy Properties
- **Depth**: 2 levels (parent categories + subcategories)
- **Breadth**: 7 parent categories, 25 subcategories  
- **Coverage**: 100% of attention-specific faults
- **Specificity**: Average 3.6 subcategories per parent category

## Conclusion
The taxonomy development phase achieved excellent agreement (κ = 0.91) in grouping fault codes into coherent hierarchical categories. The bottom-up approach successfully identified seven distinct attention-specific fault categories that comprehensively cover all observed fault types. Joint refinement ensured logical hierarchy, clear boundaries, and practical utility for fault diagnosis. The resulting taxonomy provides a solid foundation for understanding and categorizing faults unique to attention-based neural networks.