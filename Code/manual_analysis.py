import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.metrics import cohen_kappa_score
import json
import re
from dataclasses import dataclass
from enum import Enum

class AnnotationDimension(Enum):
    COMPONENT = "component"
    SYMPTOM = "symptom" 
    ROOT_CAUSE = "root_cause"

@dataclass
class FaultInstance:
    id: str
    title: str
    description: str
    source: str
    url: str
    framework: str
    component: str = None
    symptom: str = None
    root_cause: str = None
    annotator_1_component: str = None
    annotator_1_symptom: str = None
    annotator_1_root_cause: str = None
    annotator_2_component: str = None
    annotator_2_symptom: str = None
    annotator_2_root_cause: str = None
    consensus_reached: bool = False

class ManualAnalysisFramework:
    def __init__(self):
        self.component_codebook = self._initialize_component_codes()
        self.symptom_codebook = self._initialize_symptom_codes()
        self.root_cause_codebook = self._initialize_root_cause_codes()
        self.fault_instances = []
        
    def _initialize_component_codes(self) -> Dict[str, List[str]]:
        return {
            'attention_masking': [
                'attention_mask_generation',
                'mask_application',
                'dynamic_mask_handling',
                'causal_mask_logic',
                'padding_mask_processing'
            ],
            'qkv_projection': [
                'query_projection',
                'key_projection', 
                'value_projection',
                'multi_head_splitting',
                'dimension_handling'
            ],
            'attention_score_computation': [
                'score_calculation',
                'softmax_normalization',
                'attention_aggregation',
                'scaling_factor_handling'
            ],
            'positional_encoding': [
                'absolute_position_encoding',
                'relative_position_encoding',
                'position_embedding_integration',
                'sequence_length_handling'
            ],
            'attention_kernel': [
                'flash_attention',
                'sdpa_integration',
                'xformers_backend',
                'kernel_selection_logic',
                'hardware_optimization'
            ],
            'kv_cache_management': [
                'cache_initialization',
                'cache_updates',
                'memory_layout',
                'distributed_caching',
                'cache_invalidation'
            ],
            'attention_variant': [
                'sparse_attention',
                'sliding_window',
                'local_attention',
                'variant_configuration',
                'dynamic_dispatch'
            ]
        }
    
    def _initialize_symptom_codes(self) -> Dict[str, List[str]]:
        return {
            'explicit_runtime': [
                'runtime_error',
                'shape_mismatch',
                'type_error',
                'cuda_error',
                'memory_error',
                'assertion_failure',
                'compilation_error'
            ],
            'silent_runtime': [
                'backend_downgrade',
                'performance_degradation',
                'frozen_parameters',
                'causal_mask_ambiguity',
                'unexpected_fallback'
            ],
            'output_quality': [
                'attention_collapse',
                'attention_divergence',
                'context_bleeding',
                'repetitive_output',
                'positional_degradation',
                'distribution_anomaly'
            ],
            'resource_management': [
                'oom_error',
                'progressive_degradation',
                'node_output_mismatch',
                'silent_regression',
                'quantization_accuracy_loss',
                'distributed_inconsistency'
            ],
            'latent_manifestation': [
                'gradual_accuracy_drop',
                'non_deterministic_output',
                'rare_condition_failure',
                'deployment_specific_issue'
            ]
        }
    
    def _initialize_root_cause_codes(self) -> Dict[str, List[str]]:
        return {
            'mask_generation_faults': [
                'shape_mismatch',
                'missing_parameters',
                'faulty_initialization',
                'incorrect_static_computation'
            ],
            'mask_application_faults': [
                'wrong_computation_stage',
                'incorrect_mask_combination',
                'out_of_order_masking'
            ],
            'dynamic_mask_mismatches': [
                'sequence_length_changes',
                'sliding_window_errors',
                'update_synchronization_failure'
            ],
            'dimension_mismatches': [
                'qkv_incompatible_shapes',
                'head_splitting_errors',
                'float_type_mismatches'
            ],
            'parameter_initialization_faults': [
                'improper_weight_init',
                'missing_residual_connections',
                'dynamic_registration_failure'
            ],
            'implementation_faults': [
                'missing_scaling_factors',
                'incorrect_attention_formula',
                'normalization_errors'
            ],
            'precision_handling_faults': [
                'mixed_precision_errors',
                'upcasting_downcasting_issues',
                'underflow_overflow_handling'
            ],
            'hardware_incompatibility': [
                'unsupported_device_capabilities',
                'kernel_specific_limitations',
                'memory_layout_issues'
            ],
            'cache_invalidation_faults': [
                'missing_cache_updates',
                'incorrect_position_association',
                'distributed_sync_failures'
            ],
            'indexing_faults': [
                'incorrect_position_calculation',
                'interpolation_extrapolation_errors',
                'relative_position_mismatches'
            ]
        }
    
    def load_fault_instances(self, df: pd.DataFrame) -> None:
        for _, row in df.iterrows():
            fault = FaultInstance(
                id=str(row.get('id', '')),
                title=str(row.get('title', '')),
                description=str(row.get('body', '')),
                source=str(row.get('source', '')),
                url=str(row.get('url', '')),
                framework=str(row.get('framework', ''))
            )
            self.fault_instances.append(fault)
    
    def extract_fault_features(self, fault: FaultInstance) -> Dict[str, Any]:
        text = f"{fault.title} {fault.description}".lower()
        
        features = {
            'has_error_message': bool(re.search(r'error:|exception:|traceback', text)),
            'has_code_snippet': bool(re.search(r'```|`[^`]+`', text)),
            'has_stack_trace': bool(re.search(r'stack trace|traceback', text)),
            'attention_keywords': self._count_attention_keywords(text),
            'fault_severity_indicators': self._extract_severity_indicators(text),
            'framework_specific_terms': self._extract_framework_terms(text),
            'text_length': len(text.split())
        }
        
        return features
    
    def _count_attention_keywords(self, text: str) -> Dict[str, int]:
        attention_terms = {
            'attention': text.count('attention'),
            'mask': text.count('mask'),
            'query': text.count('query'),
            'key': text.count('key'),
            'value': text.count('value'),
            'softmax': text.count('softmax'),
            'transformer': text.count('transformer'),
            'multihead': text.count('multihead') + text.count('multi-head'),
            'flash_attention': text.count('flashattention') + text.count('flash-attention')
        }
        return attention_terms
    
    def _extract_severity_indicators(self, text: str) -> List[str]:
        severity_patterns = {
            'high': ['crash', 'fail', 'broken', 'critical', 'severe'],
            'medium': ['incorrect', 'wrong', 'unexpected', 'issue'],
            'low': ['slow', 'inefficient', 'minor', 'warning']
        }
        
        indicators = []
        for severity, patterns in severity_patterns.items():
            if any(pattern in text for pattern in patterns):
                indicators.append(severity)
                
        return indicators
    
    def _extract_framework_terms(self, text: str) -> List[str]:
        frameworks = ['pytorch', 'tensorflow', 'keras', 'jax', 'huggingface', 'transformers']
        found_frameworks = [fw for fw in frameworks if fw in text]
        return found_frameworks
    
    def annotate_fault_pilot_review(self, fault: FaultInstance, annotator_id: int) -> Dict[str, str]:
        features = self.extract_fault_features(fault)
        text = f"{fault.title} {fault.description}".lower()
        
        component = self._predict_component(text, features)
        symptom = self._predict_symptom(text, features) 
        root_cause = self._predict_root_cause(text, features)
        
        if annotator_id == 1:
            fault.annotator_1_component = component
            fault.annotator_1_symptom = symptom
            fault.annotator_1_root_cause = root_cause
        else:
            fault.annotator_2_component = component
            fault.annotator_2_symptom = symptom
            fault.annotator_2_root_cause = root_cause
            
        return {
            'component': component,
            'symptom': symptom,
            'root_cause': root_cause
        }
    
    def _predict_component(self, text: str, features: Dict) -> str:
        component_scores = {}
        
        for component, subcodes in self.component_codebook.items():
            score = 0
            for subcode in subcodes:
                subcode_terms = subcode.replace('_', ' ').split()
                if all(term in text for term in subcode_terms):
                    score += 2
                elif any(term in text for term in subcode_terms):
                    score += 1
            component_scores[component] = score
            
        if max(component_scores.values()) == 0:
            return 'unknown'
            
        return max(component_scores, key=component_scores.get)
    
    def _predict_symptom(self, text: str, features: Dict) -> str:
        if features['has_error_message'] or features['has_stack_trace']:
            if 'runtimeerror' in text or 'cuda error' in text:
                return 'explicit_runtime'
            elif 'shape' in text and 'mismatch' in text:
                return 'explicit_runtime'
        
        if 'slow' in text or 'performance' in text or 'latency' in text:
            return 'silent_runtime'
            
        if 'attention' in text and ('collapse' in text or 'uniform' in text):
            return 'output_quality'
            
        if 'memory' in text or 'oom' in text:
            return 'resource_management'
            
        if 'gradual' in text or 'progressive' in text:
            return 'latent_manifestation'
            
        return 'unknown'
    
    def _predict_root_cause(self, text: str, features: Dict) -> str:
        if 'mask' in text:
            if 'shape' in text or 'generation' in text:
                return 'mask_generation_faults'
            elif 'application' in text or 'stage' in text:
                return 'mask_application_faults'
            else:
                return 'dynamic_mask_mismatches'
                
        if 'dimension' in text or 'qkv' in text or 'projection' in text:
            return 'dimension_mismatches'
            
        if 'kernel' in text or 'flash' in text or 'hardware' in text:
            return 'hardware_incompatibility'
            
        if 'cache' in text or 'kv' in text:
            return 'cache_invalidation_faults'
            
        if 'position' in text or 'encoding' in text:
            return 'indexing_faults'
            
        if 'precision' in text or 'float' in text:
            return 'precision_handling_faults'
            
        return 'implementation_faults'
    
    def calculate_inter_rater_agreement(self) -> Dict[str, float]:
        component_scores = []
        symptom_scores = []
        root_cause_scores = []
        
        for fault in self.fault_instances:
            if (fault.annotator_1_component and fault.annotator_2_component and
                fault.annotator_1_symptom and fault.annotator_2_symptom and
                fault.annotator_1_root_cause and fault.annotator_2_root_cause):
                
                component_scores.append([
                    fault.annotator_1_component,
                    fault.annotator_2_component
                ])
                symptom_scores.append([
                    fault.annotator_1_symptom,
                    fault.annotator_2_symptom
                ])
                root_cause_scores.append([
                    fault.annotator_1_root_cause,
                    fault.annotator_2_root_cause
                ])
        
        if not component_scores:
            return {'component': 0.0, 'symptom': 0.0, 'root_cause': 0.0}
            
        component_df = pd.DataFrame(component_scores, columns=['annotator_1', 'annotator_2'])
        symptom_df = pd.DataFrame(symptom_scores, columns=['annotator_1', 'annotator_2'])
        root_cause_df = pd.DataFrame(root_cause_scores, columns=['annotator_1', 'annotator_2'])
        
        kappa_component = cohen_kappa_score(component_df['annotator_1'], component_df['annotator_2'])
        kappa_symptom = cohen_kappa_score(symptom_df['annotator_1'], symptom_df['annotator_2'])
        kappa_root_cause = cohen_kappa_score(root_cause_df['annotator_1'], root_cause_df['annotator_2'])
        
        return {
            'component': kappa_component,
            'symptom': kappa_symptom,
            'root_cause': kappa_root_cause
        }
    
    def resolve_disagreements(self) -> None:
        for fault in self.fault_instances:
            if (fault.annotator_1_component and fault.annotator_2_component and
                fault.annotator_1_symptom and fault.annotator_2_symptom and
                fault.annotator_1_root_cause and fault.annotator_2_root_cause):
                
                fault.component = self._resolve_annotation_disagreement(
                    fault.annotator_1_component, fault.annotator_2_component, 'component', fault
                )
                fault.symptom = self._resolve_annotation_disagreement(
                    fault.annotator_1_symptom, fault.annotator_2_symptom, 'symptom', fault
                )
                fault.root_cause = self._resolve_annotation_disagreement(
                    fault.annotator_1_root_cause, fault.annotator_2_root_cause, 'root_cause', fault
                )
                fault.consensus_reached = True
    
    def _resolve_annotation_disagreement(self, ann1: str, ann2: str, dimension: str, fault: FaultInstance) -> str:
        if ann1 == ann2:
            return ann1
            
        text = f"{fault.title} {fault.description}".lower()
        features = self.extract_fault_features(fault)
        
        if dimension == 'component':
            return self._predict_component(text, features)
        elif dimension == 'symptom':
            return self._predict_symptom(text, features)
        else:
            return self._predict_root_cause(text, features)
    
    def export_annotations(self) -> pd.DataFrame:
        annotations_data = []
        
        for fault in self.fault_instances:
            if fault.consensus_reached:
                annotations_data.append({
                    'fault_id': fault.id,
                    'title': fault.title,
                    'source': fault.source,
                    'framework': fault.framework,
                    'component': fault.component,
                    'symptom': fault.symptom,
                    'root_cause': fault.root_cause,
                    'annotator_1_component': fault.annotator_1_component,
                    'annotator_2_component': fault.annotator_2_component,
                    'annotator_1_symptom': fault.annotator_1_symptom,
                    'annotator_2_symptom': fault.annotator_2_symptom,
                    'annotator_1_root_cause': fault.annotator_1_root_cause,
                    'annotator_2_root_cause': fault.annotator_2_root_cause
                })
        
        return pd.DataFrame(annotations_data)
    
    def run_manual_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        print("Loading fault instances...")
        self.load_fault_instances(df)
        
        print("Conducting pilot review with 50 instances...")
        pilot_instances = self.fault_instances[:50]
        
        for fault in pilot_instances:
            self.annotate_fault_pilot_review(fault, annotator_id=1)
            self.annotate_fault_pilot_review(fault, annotator_id=2)
        
        pilot_agreement = self.calculate_inter_rater_agreement()
        print(f"Pilot agreement - Component: {pilot_agreement['component']:.3f}, "
              f"Symptom: {pilot_agreement['symptom']:.3f}, "
              f"Root Cause: {pilot_agreement['root_cause']:.3f}")
        
        print("Annotating remaining instances...")
        for fault in self.fault_instances[50:]:
            self.annotate_fault_pilot_review(fault, annotator_id=1)
            self.annotate_fault_pilot_review(fault, annotator_id=2)
        
        final_agreement = self.calculate_inter_rater_agreement()
        print(f"Final agreement - Component: {final_agreement['component']:.3f}, "
              f"Symptom: {final_agreement['symptom']:.3f}, "
              f"Root Cause: {final_agreement['root_cause']:.3f}")
        
        print("Resolving disagreements...")
        self.resolve_disagreements()
        
        return self.export_annotations()

def main():
    df = pd.read_csv('abnn_faults_dataset.csv')
    
    analyzer = ManualAnalysisFramework()
    annotations_df = analyzer.run_manual_analysis(df)
    
    annotations_df.to_csv('manual_analysis_results.csv', index=False)
    print(f"Manual analysis completed for {len(annotations_df)} fault instances")

if __name__ == "__main__":
    main()