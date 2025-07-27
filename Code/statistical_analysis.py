import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import Counter, defaultdict
from scipy.stats import chi2_contingency, chi2
from sklearn.metrics import accuracy_score, precision_score, recall_score
import json
from dataclasses import dataclass
import itertools

@dataclass
class DiagnosticHeuristic:
    name: str
    pattern_description: str
    fault_category: str
    support_count: int
    support_percentage: float
    confidence: float
    recall: float
    pattern_conditions: Dict[str, Any]

class StatisticalAnalyzer:
    def __init__(self):
        self.symptom_root_cause_pairs = []
        self.diagnostic_heuristics = []
        self.correlation_matrix = None
        
    def load_fault_data(self, annotations_df: pd.DataFrame) -> None:
        self.annotations_df = annotations_df
        self.fault_data = []
        
        for _, row in annotations_df.iterrows():
            if (row['component'] != 'unknown' and 
                row['symptom'] != 'unknown' and 
                row['root_cause'] != 'unknown'):
                
                fault_record = {
                    'fault_id': row['fault_id'],
                    'component': row['component'],
                    'symptom': row['symptom'],
                    'root_cause': row['root_cause'],
                    'framework': row['framework'],
                    'source': row['source']
                }
                self.fault_data.append(fault_record)
    
    def perform_cooccurrence_analysis(self, min_support: int = 12) -> List[Tuple[str, str, int]]:
        symptom_root_pairs = defaultdict(int)
        
        for fault in self.fault_data:
            if self._is_attention_specific_component(fault['component']):
                pair = (fault['symptom'], fault['root_cause'])
                symptom_root_pairs[pair] += 1
        
        significant_pairs = [(symptom, root_cause, count) 
                           for (symptom, root_cause), count in symptom_root_pairs.items()
                           if count >= min_support]
        
        significant_pairs.sort(key=lambda x: x[2], reverse=True)
        self.symptom_root_cause_pairs = significant_pairs
        
        return significant_pairs
    
    def _is_attention_specific_component(self, component: str) -> bool:
        attention_components = {
            'attention_masking',
            'qkv_projection',
            'attention_score_computation', 
            'positional_encoding',
            'attention_kernel',
            'kv_cache_management',
            'attention_variant'
        }
        return component in attention_components
    
    def test_symptom_root_cause_independence(self) -> Dict[str, float]:
        attention_faults = [f for f in self.fault_data 
                          if self._is_attention_specific_component(f['component'])]
        
        if len(attention_faults) < 10:
            return {'chi_square': 0.0, 'p_value': 1.0, 'significant': False}
        
        symptoms = [f['symptom'] for f in attention_faults]
        root_causes = [f['root_cause'] for f in attention_faults]
        
        symptom_categories = list(set(symptoms))
        root_cause_categories = list(set(root_causes))
        
        contingency_table = np.zeros((len(symptom_categories), len(root_cause_categories)))
        
        for i, symptom in enumerate(symptom_categories):
            for j, root_cause in enumerate(root_cause_categories):
                count = sum(1 for f in attention_faults 
                          if f['symptom'] == symptom and f['root_cause'] == root_cause)
                contingency_table[i, j] = count
        
        if contingency_table.sum() == 0:
            return {'chi_square': 0.0, 'p_value': 1.0, 'significant': False}
        
        chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)
        
        critical_value = chi2.ppf(0.95, dof)
        significant = chi2_stat > critical_value
        
        return {
            'chi_square': chi2_stat,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'significant': significant,
            'critical_value': critical_value
        }
    
    def develop_diagnostic_heuristics(self) -> List[DiagnosticHeuristic]:
        heuristics = []
        
        heuristic_1 = self._develop_qkv_dimension_heuristic()
        if heuristic_1:
            heuristics.append(heuristic_1)
        
        heuristic_2 = self._develop_causal_masking_heuristic()
        if heuristic_2:
            heuristics.append(heuristic_2)
        
        heuristic_3 = self._develop_mask_shape_heuristic()
        if heuristic_3:
            heuristics.append(heuristic_3)
        
        heuristic_4 = self._develop_kernel_limits_heuristic()
        if heuristic_4:
            heuristics.append(heuristic_4)
        
        self.diagnostic_heuristics = heuristics
        return heuristics
    
    def _develop_qkv_dimension_heuristic(self) -> DiagnosticHeuristic:
        qkv_faults = [f for f in self.fault_data 
                     if f['component'] == 'qkv_projection' and f['root_cause'] == 'dimension_mismatches']
        
        if len(qkv_faults) < 5:
            return None
        
        total_attention_faults = len([f for f in self.fault_data 
                                    if self._is_attention_specific_component(f['component'])])
        
        support_count = len(qkv_faults)
        support_percentage = (support_count / total_attention_faults) * 100
        
        qkv_projection_faults = [f for f in self.fault_data if f['component'] == 'qkv_projection']
        confidence = len(qkv_faults) / len(qkv_projection_faults) if qkv_projection_faults else 0
        
        dimension_mismatch_faults = [f for f in self.fault_data if f['root_cause'] == 'dimension_mismatches']
        recall = len(qkv_faults) / len(dimension_mismatch_faults) if dimension_mismatch_faults else 0
        
        return DiagnosticHeuristic(
            name="QKV Dimension Mismatch Heuristic",
            pattern_description="If d_q ≠ d_k or d_m ≠ n_h*d_h or dtype_Q ≠ dtype_K or dtype_K ≠ dtype_V or ∃ x ∈ {Q,K,V} : x contains NaN/Inf",
            fault_category="QKV Projection & Multi-Head Handling",
            support_count=support_count,
            support_percentage=support_percentage,
            confidence=confidence * 100,
            recall=recall * 100,
            pattern_conditions={
                'dimension_compatibility': 'd_q == d_k',
                'multihead_splitting': 'd_m == n_h * d_h', 
                'dtype_consistency': 'dtype_Q == dtype_K == dtype_V',
                'numerical_validity': 'no NaN/Inf in Q,K,V'
            }
        )
    
    def _develop_causal_masking_heuristic(self) -> DiagnosticHeuristic:
        mask_faults = [f for f in self.fault_data 
                      if f['component'] == 'attention_masking' and 
                      'mask_generation' in f['root_cause'] or 'dynamic_mask' in f['root_cause']]
        
        if len(mask_faults) < 5:
            return None
        
        total_attention_faults = len([f for f in self.fault_data 
                                    if self._is_attention_specific_component(f['component'])])
        
        support_count = len(mask_faults)
        support_percentage = (support_count / total_attention_faults) * 100
        
        attention_mask_faults = [f for f in self.fault_data if f['component'] == 'attention_masking']
        confidence = len(mask_faults) / len(attention_mask_faults) if attention_mask_faults else 0
        
        mask_related_faults = [f for f in self.fault_data 
                              if 'mask' in f['root_cause'] or f['component'] == 'attention_masking']
        recall = len(mask_faults) / len(mask_related_faults) if mask_related_faults else 0
        
        return DiagnosticHeuristic(
            name="Causal Masking Heuristic",
            pattern_description="If H_W < 0.1 or ∑_{i>j} M_{i,j} ≠ 0 or max_indices ≥ L or |∑_j W_{ij} - 1| > 10^{-6} ∀i",
            fault_category="Attention Masking",
            support_count=support_count,
            support_percentage=support_percentage,
            confidence=confidence * 100,
            recall=recall * 100,
            pattern_conditions={
                'attention_entropy': 'H_W >= 0.1',
                'causal_constraint': 'M_{i,j} == 0 for j > i',
                'index_bounds': 'max_indices < L',
                'probability_normalization': '|∑_j W_{ij} - 1| <= 10^{-6}'
            }
        )
    
    def _develop_mask_shape_heuristic(self) -> DiagnosticHeuristic:
        shape_faults = [f for f in self.fault_data 
                       if f['component'] == 'attention_masking' and 
                       'shape' in f['root_cause'] or 'dimension' in f['root_cause']]
        
        if len(shape_faults) < 5:
            return None
        
        total_attention_faults = len([f for f in self.fault_data 
                                    if self._is_attention_specific_component(f['component'])])
        
        support_count = len(shape_faults)
        support_percentage = (support_count / total_attention_faults) * 100
        
        mask_faults = [f for f in self.fault_data if f['component'] == 'attention_masking']
        confidence = len(shape_faults) / len(mask_faults) if mask_faults else 0
        
        shape_related_faults = [f for f in self.fault_data if 'shape' in f['root_cause']]
        recall = len(shape_faults) / len(shape_related_faults) if shape_related_faults else 0
        
        return DiagnosticHeuristic(
            name="Mask Shape Compatibility Heuristic", 
            pattern_description="If shape_M ≠ shape_S or ∃ x ∈ M : x is NaN/Inf or ∃ i,j s.t. P_j = 0 and M_{i,j} ≠ mask_value",
            fault_category="Attention Masking",
            support_count=support_count,
            support_percentage=support_percentage,
            confidence=confidence * 100,
            recall=recall * 100,
            pattern_conditions={
                'shape_compatibility': 'shape_M == shape_S',
                'numerical_validity': 'no NaN/Inf in mask',
                'padding_alignment': 'P_j == 0 implies M_{i,j} == mask_value'
            }
        )
    
    def _develop_kernel_limits_heuristic(self) -> DiagnosticHeuristic:
        kernel_faults = [f for f in self.fault_data 
                        if f['component'] == 'attention_kernel' and 
                        'hardware' in f['root_cause'] or 'memory' in f['root_cause']]
        
        if len(kernel_faults) < 5:
            return None
        
        total_attention_faults = len([f for f in self.fault_data 
                                    if self._is_attention_specific_component(f['component'])])
        
        support_count = len(kernel_faults)
        support_percentage = (support_count / total_attention_faults) * 100
        
        kernel_related_faults = [f for f in self.fault_data if f['component'] == 'attention_kernel']
        confidence = len(kernel_faults) / len(kernel_related_faults) if kernel_related_faults else 0
        
        hardware_faults = [f for f in self.fault_data if 'hardware' in f['root_cause']]
        recall = len(kernel_faults) / len(hardware_faults) if hardware_faults else 0
        
        return DiagnosticHeuristic(
            name="Kernel Resource Limits Heuristic",
            pattern_description="If L > L_max or B × L² × d_h > M_avail",
            fault_category="Attention Kernel Selection & Integration",
            support_count=support_count,
            support_percentage=support_percentage,
            confidence=confidence * 100,
            recall=recall * 100,
            pattern_conditions={
                'sequence_length_limit': 'L <= L_max',
                'memory_capacity': 'B * L^2 * d_h <= M_avail'
            }
        )
    
    def calculate_heuristic_coverage(self) -> Dict[str, Any]:
        if not self.diagnostic_heuristics:
            return {'total_coverage': 0.0, 'individual_coverage': {}}
        
        attention_faults = [f for f in self.fault_data 
                          if self._is_attention_specific_component(f['component'])]
        
        total_explained = 0
        individual_coverage = {}
        
        for heuristic in self.diagnostic_heuristics:
            individual_coverage[heuristic.name] = {
                'support_count': heuristic.support_count,
                'support_percentage': heuristic.support_percentage,
                'confidence': heuristic.confidence,
                'recall': heuristic.recall
            }
            total_explained += heuristic.support_count
        
        total_coverage = (total_explained / len(attention_faults)) * 100 if attention_faults else 0
        
        return {
            'total_coverage': total_coverage,
            'individual_coverage': individual_coverage,
            'total_attention_faults': len(attention_faults),
            'total_explained_faults': total_explained
        }
    
    def analyze_symptom_patterns(self) -> Dict[str, Any]:
        attention_faults = [f for f in self.fault_data 
                          if self._is_attention_specific_component(f['component'])]
        
        symptom_counts = Counter([f['symptom'] for f in attention_faults])
        component_symptom_pairs = Counter([(f['component'], f['symptom']) for f in attention_faults])
        
        observability_analysis = {
            'explicit': len([f for f in attention_faults if f['symptom'] == 'explicit_runtime']),
            'silent': len([f for f in attention_faults if f['symptom'] == 'silent_runtime']),
            'latent': len([f for f in attention_faults if f['symptom'] == 'latent_manifestation'])
        }
        
        total_faults = len(attention_faults)
        observability_percentages = {
            k: (v / total_faults * 100) if total_faults > 0 else 0 
            for k, v in observability_analysis.items()
        }
        
        return {
            'symptom_distribution': dict(symptom_counts),
            'observability_analysis': observability_analysis,
            'observability_percentages': observability_percentages,
            'component_symptom_associations': dict(component_symptom_pairs.most_common(10))
        }
    
    def export_statistical_results(self) -> Dict[str, Any]:
        cooccurrence_results = self.perform_cooccurrence_analysis()
        independence_test = self.test_symptom_root_cause_independence()
        heuristics = self.develop_diagnostic_heuristics()
        heuristic_coverage = self.calculate_heuristic_coverage()
        symptom_patterns = self.analyze_symptom_patterns()
        
        results = {
            'cooccurrence_analysis': {
                'significant_pairs': cooccurrence_results[:18],
                'total_pairs_found': len(cooccurrence_results),
                'min_support_threshold': 12
            },
            'independence_test': independence_test,
            'diagnostic_heuristics': [
                {
                    'name': h.name,
                    'pattern_description': h.pattern_description,
                    'fault_category': h.fault_category,
                    'support_count': h.support_count,
                    'support_percentage': h.support_percentage,
                    'confidence': h.confidence,
                    'recall': h.recall,
                    'pattern_conditions': h.pattern_conditions
                }
                for h in heuristics
            ],
            'heuristic_coverage': heuristic_coverage,
            'symptom_patterns': symptom_patterns,
            'summary_statistics': {
                'total_fault_instances': len(self.fault_data),
                'attention_specific_instances': len([f for f in self.fault_data 
                                                  if self._is_attention_specific_component(f['component'])]),
                'heuristics_developed': len(heuristics),
                'statistical_significance': independence_test['significant']
            }
        }
        
        return results
    
    def run_statistical_analysis(self, annotations_df: pd.DataFrame) -> Dict[str, Any]:
        print("Loading fault data for statistical analysis...")
        self.load_fault_data(annotations_df)
        
        print("Performing co-occurrence analysis...")
        cooccurrence_pairs = self.perform_cooccurrence_analysis()
        print(f"Found {len(cooccurrence_pairs)} significant symptom-root cause pairs")
        
        print("Testing symptom-root cause independence...")
        independence_results = self.test_symptom_root_cause_independence()
        print(f"Chi-square test: χ² = {independence_results['chi_square']:.1f}, "
              f"p = {independence_results['p_value']:.2e}")
        
        print("Developing diagnostic heuristics...")
        heuristics = self.develop_diagnostic_heuristics()
        print(f"Developed {len(heuristics)} diagnostic heuristics")
        
        coverage = self.calculate_heuristic_coverage()
        print(f"Heuristics explain {coverage['total_coverage']:.1f}% of attention-specific faults")
        
        return self.export_statistical_results()

def main():
    annotations_df = pd.read_csv('manual_analysis_results.csv')
    
    analyzer = StatisticalAnalyzer()
    statistical_results = analyzer.run_statistical_analysis(annotations_df)
    
    with open('statistical_analysis_results.json', 'w') as f:
        json.dump(statistical_results, f, indent=2)
    
    print("Statistical analysis completed")
    print(f"Results include {len(statistical_results['diagnostic_heuristics'])} heuristics")
    print(f"Total coverage: {statistical_results['heuristic_coverage']['total_coverage']:.1f}%")

if __name__ == "__main__":
    main()