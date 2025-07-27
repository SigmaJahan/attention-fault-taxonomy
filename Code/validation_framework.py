import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedSampler
import warnings
warnings.filterwarnings('ignore')

class ComprehensiveValidationFramework:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or self._default_config()
        self.results = {}
        self.validation_metrics = {}
        
    def _default_config(self) -> Dict[str, Any]:
        return {
            'confidence_level': 0.95,
            'margin_of_error': 0.05,
            'min_support_threshold': 12,
            'kappa_threshold': 0.8,
            'stratification_dimensions': ['framework', 'architecture_type', 'platform_source'],
            'sample_size_classic_dnn': 384,
            'pilot_review_size': 50,
            'validation_enabled': True
        }
    
    def calculate_stratified_sample_size(self, population_size: int, 
                                       confidence_level: float = 0.95,
                                       margin_of_error: float = 0.05) -> int:
        from scipy import stats
        z_score = stats.norm.ppf(1 - (1 - confidence_level) / 2)
        
        sample_size = (z_score ** 2 * 0.5 * 0.5) / (margin_of_error ** 2)
        
        if population_size < float('inf'):
            sample_size = sample_size / (1 + (sample_size - 1) / population_size)
        
        return int(np.ceil(sample_size))
    
    def perform_stratified_sampling(self, df: pd.DataFrame, 
                                  dimensions: List[str],
                                  target_size: int) -> pd.DataFrame:
        if len(df) <= target_size:
            return df
        
        available_dims = [dim for dim in dimensions if dim in df.columns]
        if not available_dims:
            return df.sample(n=target_size, random_state=42)
        
        strata_counts = {}
        for dim in available_dims:
            strata_counts[dim] = df[dim].value_counts()
        
        primary_dim = available_dims[0]
        strata_proportions = df[primary_dim].value_counts(normalize=True)
        
        stratified_samples = []
        for stratum, proportion in strata_proportions.items():
            stratum_data = df[df[primary_dim] == stratum]
            stratum_size = max(1, int(target_size * proportion))
            
            if len(stratum_data) >= stratum_size:
                sample = stratum_data.sample(n=stratum_size, random_state=42)
            else:
                sample = stratum_data
                
            stratified_samples.append(sample)
        
        result = pd.concat(stratified_samples, ignore_index=True)
        
        if len(result) > target_size:
            result = result.sample(n=target_size, random_state=42)
        
        return result
    
    def validate_data_collection_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        quality_metrics = {
            'total_instances': len(df),
            'completeness': {},
            'diversity': {},
            'temporal_distribution': {},
            'quality_indicators': {}
        }
        
        required_fields = ['title', 'body', 'source', 'framework']
        for field in required_fields:
            if field in df.columns:
                non_null_count = df[field].notna().sum()
                quality_metrics['completeness'][field] = {
                    'non_null_count': int(non_null_count),
                    'completeness_rate': float(non_null_count / len(df))
                }
        
        if 'source' in df.columns:
            quality_metrics['diversity']['source_distribution'] = df['source'].value_counts().to_dict()
        
        if 'framework' in df.columns:
            quality_metrics['diversity']['framework_distribution'] = df['framework'].value_counts().to_dict()
        
        if 'created_at' in df.columns:
            df['created_at'] = pd.to_datetime(df['created_at'], errors='coerce')
            df['year_month'] = df['created_at'].dt.to_period('M')
            quality_metrics['temporal_distribution'] = df['year_month'].value_counts().head(10).to_dict()
        
        text_lengths = []
        for _, row in df.iterrows():
            text = str(row.get('title', '')) + ' ' + str(row.get('body', ''))
            text_lengths.append(len(text.split()))
        
        quality_metrics['quality_indicators'] = {
            'avg_text_length': float(np.mean(text_lengths)),
            'median_text_length': float(np.median(text_lengths)),
            'min_text_length': int(np.min(text_lengths)),
            'max_text_length': int(np.max(text_lengths))
        }
        
        return quality_metrics
    
    def validate_annotation_consistency(self, annotations_df: pd.DataFrame) -> Dict[str, Any]:
        consistency_metrics = {}
        
        if all(col in annotations_df.columns for col in 
               ['annotator_1_component', 'annotator_2_component']):
            
            dimensions = ['component', 'symptom', 'root_cause']
            kappa_scores = {}
            
            for dim in dimensions:
                ann1_col = f'annotator_1_{dim}'
                ann2_col = f'annotator_2_{dim}'
                
                if ann1_col in annotations_df.columns and ann2_col in annotations_df.columns:
                    valid_rows = annotations_df.dropna(subset=[ann1_col, ann2_col])
                    if len(valid_rows) > 0:
                        kappa = cohen_kappa_score(valid_rows[ann1_col], valid_rows[ann2_col])
                        kappa_scores[dim] = float(kappa)
            
            consistency_metrics['inter_rater_agreement'] = kappa_scores
            consistency_metrics['agreement_quality'] = {
                dim: 'substantial' if score > 0.8 else 'moderate' if score > 0.6 else 'fair'
                for dim, score in kappa_scores.items()
            }
        
        consensus_rates = {}
        for dim in ['component', 'symptom', 'root_cause']:
            ann1_col = f'annotator_1_{dim}'
            ann2_col = f'annotator_2_{dim}'
            if ann1_col in annotations_df.columns and ann2_col in annotations_df.columns:
                valid_rows = annotations_df.dropna(subset=[ann1_col, ann2_col])
                if len(valid_rows) > 0:
                    agreements = (valid_rows[ann1_col] == valid_rows[ann2_col]).sum()
                    consensus_rates[dim] = float(agreements / len(valid_rows))
        
        consistency_metrics['consensus_rates'] = consensus_rates
        
        return consistency_metrics
    
    def validate_taxonomy_uniqueness(self, attention_results: Dict, 
                                   classic_sample_df: pd.DataFrame) -> Dict[str, Any]:
        from manual_analysis import ManualAnalysisFramework
        
        analyzer = ManualAnalysisFramework()
        classic_components = []
        
        for _, row in classic_sample_df.iterrows():
            text = f"{row.get('title', '')} {row.get('body', '')}".lower()
            features = analyzer.extract_fault_features_from_text(text) if hasattr(analyzer, 'extract_fault_features_from_text') else {}
            component = analyzer._predict_component(text, features)
            classic_components.append(component)
        
        attention_components = set(attention_results.get('attention_specific_categories', {}).keys())
        classic_components_set = set(classic_components)
        
        overlap = attention_components.intersection(classic_components_set)
        unique_to_attention = attention_components - classic_components_set
        
        uniqueness_metrics = {
            'attention_categories': len(attention_components),
            'classic_categories': len(classic_components_set),
            'overlapping_categories': len(overlap),
            'unique_attention_categories': len(unique_to_attention),
            'uniqueness_percentage': (len(unique_to_attention) / len(attention_components) * 100) if attention_components else 0,
            'overlap_details': list(overlap),
            'unique_categories': list(unique_to_attention)
        }
        
        return uniqueness_metrics
    
    def validate_statistical_significance(self, statistical_results: Dict) -> Dict[str, Any]:
        significance_validation = {}
        
        independence_test = statistical_results.get('independence_test', {})
        if independence_test:
            significance_validation['chi_square_test'] = {
                'statistic': independence_test.get('chi_square', 0),
                'p_value': independence_test.get('p_value', 1),
                'significant': independence_test.get('significant', False),
                'interpretation': 'significant association' if independence_test.get('significant') else 'no significant association'
            }
        
        heuristics = statistical_results.get('diagnostic_heuristics', [])
        heuristic_validation = []
        
        for heuristic in heuristics:
            validation = {
                'name': heuristic['name'],
                'support_adequate': heuristic['support_count'] >= self.config['min_support_threshold'],
                'confidence_high': heuristic['confidence'] >= 80,
                'recall_acceptable': heuristic['recall'] >= 25,
                'overall_validity': (heuristic['support_count'] >= self.config['min_support_threshold'] and
                                   heuristic['confidence'] >= 80)
            }
            heuristic_validation.append(validation)
        
        significance_validation['heuristic_validation'] = heuristic_validation
        
        coverage = statistical_results.get('heuristic_coverage', {})
        significance_validation['coverage_analysis'] = {
            'total_coverage': coverage.get('total_coverage', 0),
            'coverage_adequate': coverage.get('total_coverage', 0) >= 30,
            'explanation': 'adequate' if coverage.get('total_coverage', 0) >= 30 else 'limited'
        }
        
        return significance_validation
    
    def generate_diversity_summary(self, df: pd.DataFrame, sample_size: int = 100) -> Dict[str, Any]:
        if len(df) > sample_size:
            sample_df = self.perform_stratified_sampling(
                df, self.config['stratification_dimensions'], sample_size
            )
        else:
            sample_df = df
        
        diversity_summary = {
            'sample_size': len(sample_df),
            'framework_distribution': {},
            'attention_mechanism_distribution': {},
            'model_type_distribution': {},
            'development_stage_distribution': {}
        }
        
        if 'framework' in sample_df.columns:
            diversity_summary['framework_distribution'] = sample_df['framework'].value_counts().to_dict()
        
        attention_keywords = ['llama', 'gpt', 'bert', 't5', 'flash', 'self-attention', 'multi-head']
        attention_counts = {}
        for keyword in attention_keywords:
            count = sample_df.apply(
                lambda row: keyword.lower() in str(row.get('title', '')).lower() + str(row.get('body', '')).lower(),
                axis=1
            ).sum()
            if count > 0:
                attention_counts[keyword] = int(count)
        diversity_summary['attention_mechanism_distribution'] = attention_counts
        
        model_types = ['llms', 'diffusion', 'bert_variants', 'custom_models', 'multimodal']
        model_counts = {}
        for model_type in model_types:
            count = sample_df.apply(
                lambda row: model_type.lower() in str(row.get('title', '')).lower() + str(row.get('body', '')).lower(),
                axis=1
            ).sum()
            if count > 0:
                model_counts[model_type] = int(count)
        diversity_summary['model_type_distribution'] = model_counts
        
        stages = ['pre-training', 'fine-tuning', 'optimization', 'inference', 'testing']
        stage_counts = {}
        for stage in stages:
            count = sample_df.apply(
                lambda row: stage.lower() in str(row.get('title', '')).lower() + str(row.get('body', '')).lower(),
                axis=1
            ).sum()
            if count > 0:
                stage_counts[stage] = int(count)
        diversity_summary['development_stage_distribution'] = stage_counts
        
        return diversity_summary
    
    def generate_comprehensive_validation_report(self, 
                                                abnn_df: pd.DataFrame,
                                                annotations_df: pd.DataFrame,
                                                taxonomy_results: Dict,
                                                statistical_results: Dict,
                                                classic_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        
        validation_report = {
            'validation_metadata': {
                'validation_date': datetime.now().isoformat(),
                'configuration': self.config,
                'datasets_validated': {
                    'abnn_faults': len(abnn_df),
                    'annotations': len(annotations_df),
                    'classic_faults': len(classic_df) if classic_df is not None else 0
                }
            }
        }
        
        print("Validating data collection quality...")
        validation_report['data_quality'] = self.validate_data_collection_quality(abnn_df)
        
        print("Validating annotation consistency...")
        validation_report['annotation_consistency'] = self.validate_annotation_consistency(annotations_df)
        
        if classic_df is not None:
            print("Validating taxonomy uniqueness...")
            classic_sample = self.perform_stratified_sampling(
                classic_df, ['source'], self.config['sample_size_classic_dnn']
            )
            validation_report['taxonomy_uniqueness'] = self.validate_taxonomy_uniqueness(
                taxonomy_results, classic_sample
            )
        
        print("Validating statistical significance...")
        validation_report['statistical_significance'] = self.validate_statistical_significance(statistical_results)
        
        print("Generating diversity summary...")
        validation_report['dataset_diversity'] = self.generate_diversity_summary(abnn_df)
        
        validation_report['overall_validation'] = self._compute_overall_validation_score(validation_report)
        
        return validation_report
    
    def _compute_overall_validation_score(self, validation_report: Dict) -> Dict[str, Any]:
        scores = {}
        
        data_quality = validation_report.get('data_quality', {})
        completeness_scores = [
            metrics.get('completeness_rate', 0) 
            for metrics in data_quality.get('completeness', {}).values()
        ]
        scores['data_quality'] = np.mean(completeness_scores) if completeness_scores else 0
        
        annotation_consistency = validation_report.get('annotation_consistency', {})
        kappa_scores = list(annotation_consistency.get('inter_rater_agreement', {}).values())
        scores['annotation_quality'] = np.mean(kappa_scores) if kappa_scores else 0
        
        taxonomy_uniqueness = validation_report.get('taxonomy_uniqueness', {})
        scores['taxonomy_uniqueness'] = taxonomy_uniqueness.get('uniqueness_percentage', 0) / 100
        
        statistical_significance = validation_report.get('statistical_significance', {})
        chi_square = statistical_significance.get('chi_square_test', {})
        scores['statistical_validity'] = 1.0 if chi_square.get('significant', False) else 0.5
        
        overall_score = np.mean(list(scores.values()))
        
        return {
            'component_scores': scores,
            'overall_score': float(overall_score),
            'validation_grade': self._get_validation_grade(overall_score),
            'recommendations': self._generate_validation_recommendations(scores)
        }
    
    def _get_validation_grade(self, score: float) -> str:
        if score >= 0.9:
            return 'Excellent'
        elif score >= 0.8:
            return 'Good'
        elif score >= 0.7:
            return 'Satisfactory'
        elif score >= 0.6:
            return 'Needs Improvement'
        else:
            return 'Poor'
    
    def _generate_validation_recommendations(self, scores: Dict[str, float]) -> List[str]:
        recommendations = []
        
        if scores.get('data_quality', 0) < 0.8:
            recommendations.append("Improve data collection completeness and quality filtering")
        
        if scores.get('annotation_quality', 0) < 0.8:
            recommendations.append("Enhance annotator training and consensus protocols")
        
        if scores.get('taxonomy_uniqueness', 0) < 0.5:
            recommendations.append("Strengthen distinction between attention-specific and general categories")
        
        if scores.get('statistical_validity', 0) < 0.8:
            recommendations.append("Increase sample size or refine statistical analysis methods")
        
        if not recommendations:
            recommendations.append("Validation metrics meet research standards")
        
        return recommendations
    
    def run_comprehensive_validation(self,
                                   abnn_df: pd.DataFrame,
                                   annotations_df: pd.DataFrame, 
                                   taxonomy_results: Dict,
                                   statistical_results: Dict,
                                   classic_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        
        print("Starting comprehensive validation framework...")
        print(f"ABNN dataset: {len(abnn_df)} instances")
        print(f"Annotations: {len(annotations_df)} instances")
        if classic_df is not None:
            print(f"Classic DNN dataset: {len(classic_df)} instances")
        
        validation_report = self.generate_comprehensive_validation_report(
            abnn_df, annotations_df, taxonomy_results, statistical_results, classic_df
        )
        
        overall_validation = validation_report['overall_validation']
        print(f"\nValidation completed with overall score: {overall_validation['overall_score']:.3f}")
        print(f"Validation grade: {overall_validation['validation_grade']}")
        
        if overall_validation['recommendations']:
            print("Recommendations:")
            for rec in overall_validation['recommendations']:
                print(f"  - {rec}")
        
        return validation_report

def main():
    print("Loading datasets for comprehensive validation...")
    
    try:
        abnn_df = pd.read_csv('abnn_faults_dataset.csv')
        annotations_df = pd.read_csv('manual_analysis_results.csv')
        
        with open('taxonomy_development_results.json', 'r') as f:
            taxonomy_results = json.load(f)
        
        with open('statistical_analysis_results.json', 'r') as f:
            statistical_results = json.load(f)
        
        try:
            classic_df = pd.read_csv('classic_dnn_faults_dataset.csv')
        except FileNotFoundError:
            classic_df = None
            print("Classic DNN dataset not found, proceeding without taxonomy uniqueness validation")
        
        validator = ComprehensiveValidationFramework()
        validation_report = validator.run_comprehensive_validation(
            abnn_df, annotations_df, taxonomy_results, statistical_results, classic_df
        )
        
        with open('comprehensive_validation_report.json', 'w') as f:
            json.dump(validation_report, f, indent=2)
        
        print(f"\nComprehensive validation completed")
        print(f"Report saved with overall validation score: {validation_report['overall_validation']['overall_score']:.3f}")
        
    except Exception as e:
        print(f"Error during validation: {e}")
        print("Please ensure all required datasets and results files are available")

if __name__ == "__main__":
    main()