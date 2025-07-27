import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import Counter, defaultdict
from sklearn.metrics import cohen_kappa_score
import json
from dataclasses import dataclass
from enum import Enum

@dataclass 
class TaxonomyCategory:
    name: str
    description: str
    subcategories: List[str]
    root_causes: List[str]
    frequency: int = 0
    severity_distribution: Dict[str, int] = None
    
class TaxonomyDeveloper:
    def __init__(self):
        self.attention_specific_categories = {}
        self.classic_dnn_categories = {}
        self.fault_mappings = {}
        
    def load_annotations(self, annotations_df: pd.DataFrame) -> None:
        self.annotations_df = annotations_df
        self.fault_mappings = {
            row['fault_id']: {
                'component': row['component'],
                'symptom': row['symptom'], 
                'root_cause': row['root_cause'],
                'source': row['source'],
                'framework': row['framework']
            }
            for _, row in annotations_df.iterrows()
        }
        
    def identify_attention_specific_categories(self) -> Dict[str, TaxonomyCategory]:
        component_groups = defaultdict(list)
        
        for fault_id, mapping in self.fault_mappings.items():
            component = mapping['component']
            if component != 'unknown':
                component_groups[component].append(mapping)
        
        attention_categories = {}
        
        for component, faults in component_groups.items():
            if self._is_attention_specific_component(component):
                root_causes = [f['root_cause'] for f in faults if f['root_cause'] != 'unknown']
                subcategories = self._extract_subcategories(component, faults)
                
                category = TaxonomyCategory(
                    name=self._format_category_name(component),
                    description=self._generate_category_description(component, faults),
                    subcategories=subcategories,
                    root_causes=list(set(root_causes)),
                    frequency=len(faults),
                    severity_distribution=self._analyze_severity_distribution(faults)
                )
                
                attention_categories[component] = category
        
        return attention_categories
    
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
    
    def _format_category_name(self, component: str) -> str:
        name_mapping = {
            'attention_masking': 'Fault in Attention Masking',
            'qkv_projection': 'Fault in QKV Projection & Multi-Head Handling',
            'attention_score_computation': 'Fault in Attention Score Computation',
            'positional_encoding': 'Fault in Positional Encoding Integration',
            'attention_kernel': 'Fault in Attention Kernel Selection & Integration',
            'kv_cache_management': 'Fault in KV Cache Management',
            'attention_variant': 'Fault in Attention Variant Selection'
        }
        return name_mapping.get(component, component.replace('_', ' ').title())
    
    def _extract_subcategories(self, component: str, faults: List[Dict]) -> List[str]:
        root_cause_counts = Counter([f['root_cause'] for f in faults if f['root_cause'] != 'unknown'])
        
        subcategory_mapping = {
            'attention_masking': ['mask_generation_faults', 'mask_application_faults', 'dynamic_mask_mismatches'],
            'qkv_projection': ['dimension_mismatches', 'parameter_initialization_faults', 'head_interaction_faults'],
            'attention_score_computation': ['implementation_faults', 'normalization_faults', 'precision_handling_faults'],
            'positional_encoding': ['indexing_faults', 'interpolation_faults', 'relative_position_mismatches'],
            'attention_kernel': ['hardware_incompatibility', 'silent_fallback_faults', 'kernel_memory_management'],
            'kv_cache_management': ['cache_invalidation_faults', 'memory_layout_faults', 'update_synchronization_faults'],
            'attention_variant': ['dynamic_dispatch_faults', 'variant_configuration_faults']
        }
        
        return subcategory_mapping.get(component, list(root_cause_counts.keys()))
    
    def _generate_category_description(self, component: str, faults: List[Dict]) -> str:
        descriptions = {
            'attention_masking': 'Faults related to attention mask generation, application, and dynamic handling that control information flow in attention mechanisms.',
            'qkv_projection': 'Faults occurring when inputs are projected into query, key, and value spaces, including multi-head dimension handling and parameter management.',
            'attention_score_computation': 'Faults in the computation of attention scores, including scaling, normalization, and aggregation steps.',
            'positional_encoding': 'Faults in positional encoding integration, including absolute and relative position handling and sequence length management.',
            'attention_kernel': 'Faults arising from incompatibilities between attention implementations and execution environments, including optimized kernel selection.',
            'kv_cache_management': 'Faults in stateful execution of attention mechanisms during inference, including cache updates and memory management.',
            'attention_variant': 'Faults in dynamic selection and configuration of different attention variants based on runtime conditions.'
        }
        return descriptions.get(component, f'Faults related to {component.replace("_", " ")}')
    
    def _analyze_severity_distribution(self, faults: List[Dict]) -> Dict[str, int]:
        severity_counts = {'high': 0, 'medium': 0, 'low': 0}
        
        for fault in faults:
            symptom = fault.get('symptom', '')
            if symptom in ['explicit_runtime', 'resource_management']:
                severity_counts['high'] += 1
            elif symptom in ['output_quality', 'silent_runtime']:
                severity_counts['medium'] += 1
            else:
                severity_counts['low'] += 1
                
        return severity_counts
    
    def validate_taxonomy_uniqueness(self, classic_faults_df: pd.DataFrame) -> Dict[str, Any]:
        classic_fault_mappings = {}
        
        analyzer = self._get_manual_analyzer()
        
        for _, row in classic_faults_df.iterrows():
            fault_text = f"{row.get('title', '')} {row.get('body', '')}".lower()
            features = analyzer.extract_fault_features_from_text(fault_text)
            
            component = analyzer._predict_component(fault_text, features)
            classic_fault_mappings[row.get('id', '')] = component
        
        attention_components = set(self.fault_mappings[fid]['component'] for fid in self.fault_mappings)
        classic_components = set(classic_fault_mappings.values())
        
        overlap = attention_components.intersection(classic_components)
        attention_specific = attention_components - classic_components
        
        validation_results = {
            'total_attention_components': len(attention_components),
            'total_classic_components': len(classic_components),
            'overlapping_components': list(overlap),
            'attention_specific_components': list(attention_specific),
            'uniqueness_percentage': len(attention_specific) / len(attention_components) * 100 if attention_components else 0
        }
        
        return validation_results
    
    def _get_manual_analyzer(self):
        from manual_analysis import ManualAnalysisFramework
        return ManualAnalysisFramework()
    
    def calculate_category_statistics(self) -> Dict[str, Dict[str, Any]]:
        category_stats = {}
        total_attention_faults = sum(1 for f in self.fault_mappings.values() 
                                   if self._is_attention_specific_component(f['component']))
        
        for component, category in self.attention_specific_categories.items():
            component_faults = [f for f in self.fault_mappings.values() if f['component'] == component]
            
            root_cause_distribution = Counter([f['root_cause'] for f in component_faults])
            symptom_distribution = Counter([f['symptom'] for f in component_faults])
            framework_distribution = Counter([f['framework'] for f in component_faults])
            
            category_stats[category.name] = {
                'frequency': category.frequency,
                'percentage_of_attention_faults': (category.frequency / total_attention_faults * 100) if total_attention_faults > 0 else 0,
                'top_root_causes': dict(root_cause_distribution.most_common(3)),
                'symptom_distribution': dict(symptom_distribution),
                'framework_distribution': dict(framework_distribution),
                'severity_distribution': category.severity_distribution,
                'high_severity_percentage': (category.severity_distribution.get('high', 0) / category.frequency * 100) if category.frequency > 0 else 0
            }
        
        return category_stats
    
    def generate_integrated_taxonomy(self) -> Dict[str, Any]:
        existing_dnn_categories = {
            'model_faults': [
                'incorrect_model_structure',
                'layer_configuration_errors',
                'activation_function_issues'
            ],
            'data_faults': [
                'input_data_corruption',
                'labeling_errors',
                'preprocessing_issues'
            ],
            'training_faults': [
                'hyperparameter_errors',
                'optimization_issues',
                'convergence_problems'
            ],
            'framework_faults': [
                'api_misuse',
                'version_incompatibility',
                'backend_issues'
            ]
        }
        
        integrated_taxonomy = {
            'classic_dnn_categories': existing_dnn_categories,
            'attention_specific_categories': {
                category.name: {
                    'description': category.description,
                    'subcategories': category.subcategories,
                    'root_causes': category.root_causes,
                    'frequency': category.frequency
                }
                for category in self.attention_specific_categories.values()
            },
            'taxonomy_statistics': {
                'total_categories': len(existing_dnn_categories) + len(self.attention_specific_categories),
                'attention_specific_categories': len(self.attention_specific_categories),
                'classic_categories': len(existing_dnn_categories)
            }
        }
        
        return integrated_taxonomy
    
    def export_taxonomy_development_results(self) -> Dict[str, Any]:
        category_stats = self.calculate_category_statistics()
        integrated_taxonomy = self.generate_integrated_taxonomy()
        
        results = {
            'attention_specific_categories': {
                name: {
                    'description': category.description,
                    'subcategories': category.subcategories,
                    'root_causes': category.root_causes,
                    'statistics': category_stats.get(category.name, {})
                }
                for name, category in self.attention_specific_categories.items()
            },
            'category_rankings': sorted(
                [(cat.name, cat.frequency) for cat in self.attention_specific_categories.values()],
                key=lambda x: x[1], reverse=True
            ),
            'integrated_taxonomy': integrated_taxonomy,
            'development_metadata': {
                'total_fault_instances': len(self.fault_mappings),
                'attention_specific_instances': sum(1 for f in self.fault_mappings.values() 
                                                 if self._is_attention_specific_component(f['component'])),
                'categories_identified': len(self.attention_specific_categories)
            }
        }
        
        return results
    
    def run_taxonomy_development(self, annotations_df: pd.DataFrame, 
                                classic_faults_df: pd.DataFrame = None) -> Dict[str, Any]:
        print("Loading fault annotations...")
        self.load_annotations(annotations_df)
        
        print("Identifying attention-specific categories...")
        self.attention_specific_categories = self.identify_attention_specific_categories()
        
        print(f"Identified {len(self.attention_specific_categories)} attention-specific categories:")
        for category in self.attention_specific_categories.values():
            print(f"  - {category.name}: {category.frequency} instances")
        
        if classic_faults_df is not None:
            print("Validating taxonomy uniqueness against classic DNN faults...")
            validation_results = self.validate_taxonomy_uniqueness(classic_faults_df)
            print(f"Uniqueness: {validation_results['uniqueness_percentage']:.1f}% of components are attention-specific")
        
        print("Generating comprehensive taxonomy results...")
        results = self.export_taxonomy_development_results()
        
        return results

def main():
    annotations_df = pd.read_csv('manual_analysis_results.csv')
    classic_faults_df = pd.read_csv('classic_dnn_faults_dataset.csv')
    
    developer = TaxonomyDeveloper()
    taxonomy_results = developer.run_taxonomy_development(annotations_df, classic_faults_df)
    
    with open('taxonomy_development_results.json', 'w') as f:
        json.dump(taxonomy_results, f, indent=2)
    
    print("Taxonomy development completed")
    print(f"Results saved with {len(taxonomy_results['attention_specific_categories'])} categories")

if __name__ == "__main__":
    main()