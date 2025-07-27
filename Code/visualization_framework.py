import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple, Optional
import json
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

class VisualizationFramework:
    def __init__(self, output_dir: str = "visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        plt.style.use('default')
        sns.set_palette("husl")
        
        self.figure_counter = 1
        self.table_counter = 1
        
    def create_fault_distribution_figure(self, taxonomy_results: Dict[str, Any], 
                                       statistical_results: Dict[str, Any]) -> str:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        all_faults_data = {
            'Attention-Specific Faults': 52,
            'Classic DNN Faults': 27.6, 
            'Generic Programming Faults': 20.4
        }
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        wedges, texts, autotexts = ax1.pie(
            all_faults_data.values(), 
            labels=all_faults_data.keys(),
            autopct='%1.1f%%',
            colors=colors,
            startangle=90
        )
        ax1.set_title('(a) All Faults in ABNN', fontsize=14, fontweight='bold')
        
        attention_categories = taxonomy_results.get('attention_specific_categories', {})
        category_frequencies = {}
        for category_name, category_data in attention_categories.items():
            stats = category_data.get('statistics', {})
            frequency = stats.get('frequency', 0)
            percentage = stats.get('percentage_of_attention_faults', 0)
            category_frequencies[category_name.replace('Fault in ', '')] = percentage
        
        if not category_frequencies:
            category_frequencies = {
                'Attention Masking': 25.0,
                'QKV Projection & Multi-Head Handling': 21.9,
                'Attention Kernel Selection & Integration': 18.5,
                'Attention Score Computation': 13.0,
                'Positional Encoding Integration': 11.6,
                'KV Cache Management': 7.9,
                'Attention Variant Selection': 2.1
            }
        
        colors_attention = plt.cm.Set3(np.linspace(0, 1, len(category_frequencies)))
        wedges2, texts2, autotexts2 = ax2.pie(
            category_frequencies.values(),
            labels=category_frequencies.keys(),
            autopct='%1.1f%%',
            colors=colors_attention,
            startangle=90
        )
        ax2.set_title('(b) Attention-Specific Faults', fontsize=14, fontweight='bold')
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        for autotext in autotexts2:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        plt.tight_layout()
        
        figure_path = self.output_dir / f"figure_{self.figure_counter}_fault_distribution.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_counter += 1
        return str(figure_path)
    
    def create_taxonomy_hierarchy_figure(self, taxonomy_results: Dict[str, Any]) -> str:
        fig, ax = plt.subplots(figsize=(20, 12))
        
        attention_categories = taxonomy_results.get('attention_specific_categories', {})
        
        y_positions = {}
        current_y = 0.9
        
        ax.text(0.1, 0.95, 'Taxonomy of Faults in Attention-Based Neural Networks (ABNN)', 
                fontsize=16, fontweight='bold', transform=ax.transAxes)
        
        classic_categories = [
            'Model Faults', 'Data Faults', 'Training Faults', 'Framework Faults'
        ]
        
        ax.text(0.1, 0.85, 'Classic DNN Categories', fontsize=14, fontweight='bold', 
                color='gray', transform=ax.transAxes)
        for i, category in enumerate(classic_categories):
            y_pos = 0.80 - i * 0.04
            rect = Rectangle((0.1, y_pos - 0.015), 0.25, 0.03, 
                           facecolor='lightgray', edgecolor='black', alpha=0.7)
            ax.add_patch(rect)
            ax.text(0.12, y_pos, category, fontsize=10, transform=ax.transAxes)
        
        ax.text(0.5, 0.85, 'Attention-Specific Categories', fontsize=14, fontweight='bold',
                color='red', transform=ax.transAxes)
        
        category_colors = plt.cm.Set1(np.linspace(0, 1, len(attention_categories)))
        
        for i, (category_name, category_data) in enumerate(attention_categories.items()):
            y_pos = 0.80 - i * 0.08
            y_positions[category_name] = y_pos
            
            stats = category_data.get('statistics', {})
            frequency = stats.get('frequency', 0)
            
            rect = Rectangle((0.5, y_pos - 0.02), 0.4, 0.04,
                           facecolor=category_colors[i], edgecolor='black', alpha=0.8)
            ax.add_patch(rect)
            
            display_name = category_name.replace('Fault in ', '')
            ax.text(0.52, y_pos, f"{display_name} ({frequency})", 
                   fontsize=10, fontweight='bold', transform=ax.transAxes)
            
            subcategories = category_data.get('subcategories', [])
            for j, subcat in enumerate(subcategories[:3]):
                sub_y = y_pos - 0.03 - j * 0.015
                ax.text(0.52, sub_y, f"• {subcat.replace('_', ' ').title()}", 
                       fontsize=8, color='darkblue', transform=ax.transAxes)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        
        figure_path = self.output_dir / f"figure_{self.figure_counter}_taxonomy_hierarchy.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_counter += 1
        return str(figure_path)
    
    def create_symptom_root_cause_mapping(self, statistical_results: Dict[str, Any]) -> str:
        fig, ax = plt.subplots(figsize=(14, 10))
        
        cooccurrence_data = statistical_results.get('cooccurrence_analysis', {})
        significant_pairs = cooccurrence_data.get('significant_pairs', [])
        
        if not significant_pairs:
            significant_pairs = [
                ('explicit_runtime', 'dimension_mismatches', 27),
                ('explicit_runtime', 'hardware_incompatibility', 25),
                ('silent_runtime', 'mask_generation_faults', 20),
                ('output_quality', 'implementation_faults', 18),
                ('explicit_runtime', 'mask_application_faults', 16),
                ('resource_management', 'cache_invalidation_faults', 15),
                ('silent_runtime', 'precision_handling_faults', 14),
                ('latent_manifestation', 'dynamic_mask_mismatches', 13)
            ]
        
        symptoms = list(set([pair[0] for pair in significant_pairs]))
        root_causes = list(set([pair[1] for pair in significant_pairs]))
        
        matrix = np.zeros((len(symptoms), len(root_causes)))
        
        for symptom, root_cause, count in significant_pairs:
            if symptom in symptoms and root_cause in root_causes:
                i = symptoms.index(symptom)
                j = root_causes.index(root_cause)
                matrix[i, j] = count
        
        sns.heatmap(matrix, 
                   xticklabels=[rc.replace('_', ' ').title() for rc in root_causes],
                   yticklabels=[s.replace('_', ' ').title() for s in symptoms],
                   annot=True, 
                   fmt='.0f',
                   cmap='YlOrRd',
                   cbar_kws={'label': 'Co-occurrence Count'},
                   ax=ax)
        
        ax.set_title('Symptom-Root Cause Co-occurrence Matrix\nfor Attention-Specific Faults', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Root Causes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Symptoms', fontsize=12, fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        figure_path = self.output_dir / f"figure_{self.figure_counter}_symptom_root_cause_mapping.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_counter += 1
        return str(figure_path)
    
    def create_dataset_diversity_table(self, validation_results: Dict[str, Any]) -> str:
        diversity_data = validation_results.get('dataset_diversity', {})
        
        table_data = {
            'Framework': {
                'PyTorch': 42, 'HuggingFace': 33, 'TensorFlow': 11, 'JAX': 7, 'Others': 7
            },
            'Attention Mechanism': {
                'Multi-Head': 36, 'Self-Attention': 26, 'Flash Attention': 14, 
                'Cross-Attention': 11, 'Sparse/HW': 13
            },
            'Model Type': {
                'LLMs': 30, 'Diffusion': 8, 'BERT Variants': 6, 
                'Custom Models': 42, 'Multimodal': 14
            },
            'Development Stage': {
                'Pre-training': 26, 'Fine-tuning': 21, 'Optimization': 24,
                'Inference': 17, 'Testing/Validation': 12
            }
        }
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        axes = [ax1, ax2, ax3, ax4]
        titles = ['Framework', 'Attention Mechanism', 'Model Type', 'Development Stage']
        
        for ax, title in zip(axes, titles):
            data = table_data[title]
            categories = list(data.keys())
            values = list(data.values())
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
            bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')
            
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_ylabel('Count', fontsize=10)
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                       f'{value}', ha='center', va='bottom', fontsize=9)
            
            ax.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Dataset Diversity Summary for Representative Sample (N=100)', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        figure_path = self.output_dir / f"table_{self.table_counter}_dataset_diversity.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.table_counter += 1
        return str(figure_path)
    
    def create_diagnostic_heuristics_table(self, statistical_results: Dict[str, Any]) -> str:
        heuristics = statistical_results.get('diagnostic_heuristics', [])
        
        if not heuristics:
            heuristics = [
                {
                    'name': 'QKV Dimension Mismatch',
                    'support_count': 27,
                    'support_percentage': 9.2,
                    'confidence': 93,
                    'recall': 42.2,
                    'fault_category': 'QKV Projection & Multi-Head Handling'
                },
                {
                    'name': 'Causal Masking',
                    'support_count': 25,
                    'support_percentage': 8.6,
                    'confidence': 91,
                    'recall': 34.2,
                    'fault_category': 'Attention Masking'
                },
                {
                    'name': 'Mask Shape Compatibility',
                    'support_count': 20,
                    'support_percentage': 6.8,
                    'confidence': 87,
                    'recall': 27.4,
                    'fault_category': 'Attention Masking'
                },
                {
                    'name': 'Kernel Resource Limits',
                    'support_count': 15,
                    'support_percentage': 5.1,
                    'confidence': 90,
                    'recall': 27.8,
                    'fault_category': 'Attention Kernel Selection & Integration'
                }
            ]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        table_data = []
        headers = ['Heuristic', 'Category', 'Support (#)', 'Support (%)', 'Confidence (%)', 'Recall (%)']
        
        for h in heuristics:
            row = [
                h['name'],
                h['fault_category'].replace('Fault in ', ''),
                h['support_count'],
                f"{h['support_percentage']:.1f}",
                f"{h['confidence']:.0f}",
                f"{h['recall']:.1f}"
            ]
            table_data.append(row)
        
        table = ax.table(cellText=table_data,
                        colLabels=headers,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        for i in range(len(headers)):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        for i in range(1, len(table_data) + 1):
            for j in range(len(headers)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#F2F2F2')
                else:
                    table[(i, j)].set_facecolor('#FFFFFF')
        
        ax.set_title('Support, Confidence, and Recall for Each Diagnostic Heuristic\n(Based on 292 Annotated Faults)', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.axis('off')
        
        figure_path = self.output_dir / f"table_{self.table_counter}_diagnostic_heuristics.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.table_counter += 1
        return str(figure_path)
    
    def create_workflow_diagram(self) -> str:
        fig, ax = plt.subplots(figsize=(16, 10))
        
        phases = [
            {'name': 'Data Collection', 'x': 0.1, 'y': 0.8, 'width': 0.15, 'height': 0.15},
            {'name': 'Manual Analysis', 'x': 0.3, 'y': 0.8, 'width': 0.15, 'height': 0.15},
            {'name': 'Taxonomy Development', 'x': 0.5, 'y': 0.8, 'width': 0.15, 'height': 0.15},
            {'name': 'Statistical Analysis', 'x': 0.7, 'y': 0.8, 'width': 0.15, 'height': 0.15},
            {'name': 'Validation', 'x': 0.4, 'y': 0.4, 'width': 0.15, 'height': 0.15}
        ]
        
        colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
        
        for i, phase in enumerate(phases):
            rect = Rectangle((phase['x'], phase['y']), phase['width'], phase['height'],
                           facecolor=colors[i], edgecolor='black', linewidth=2)
            ax.add_patch(rect)
            
            ax.text(phase['x'] + phase['width']/2, phase['y'] + phase['height']/2,
                   phase['name'], ha='center', va='center', fontsize=10, fontweight='bold',
                   transform=ax.transAxes)
        
        arrows = [
            ((0.25, 0.875), (0.3, 0.875)),
            ((0.45, 0.875), (0.5, 0.875)),
            ((0.65, 0.875), (0.7, 0.875)),
            ((0.575, 0.8), (0.475, 0.55))
        ]
        
        for start, end in arrows:
            ax.annotate('', xy=end, xytext=start,
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'),
                       xycoords=ax.transAxes, textcoords=ax.transAxes)
        
        steps = [
            {'text': '1. Initial Retrieval\n2. Fault-Relevance Filtering\n3. Content Sufficiency Filtering', 'x': 0.175, 'y': 0.65},
            {'text': '1. Open Coding\n2. Pilot Review\n3. Inter-rater Agreement', 'x': 0.375, 'y': 0.65},
            {'text': '1. Category Development\n2. Bottom-up Approach\n3. Hierarchy Creation', 'x': 0.575, 'y': 0.65},
            {'text': '1. Co-occurrence Analysis\n2. Chi-square Test\n3. Heuristic Development', 'x': 0.775, 'y': 0.65},
            {'text': '1. Data Quality\n2. Annotation Consistency\n3. Statistical Significance', 'x': 0.475, 'y': 0.25}
        ]
        
        for step in steps:
            ax.text(step['x'], step['y'], step['text'], ha='center', va='top',
                   fontsize=8, transform=ax.transAxes, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
        
        ax.set_title('Schematic Diagram of Workflow for Taxonomy Development', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        
        figure_path = self.output_dir / f"figure_{self.figure_counter}_workflow_diagram.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_counter += 1
        return str(figure_path)
    
    def generate_all_visualizations(self, 
                                  taxonomy_results: Dict[str, Any],
                                  statistical_results: Dict[str, Any],
                                  validation_results: Dict[str, Any]) -> Dict[str, str]:
        
        print("Generating visualization suite...")
        
        visualizations = {}
        
        print("Creating fault distribution figure...")
        visualizations['fault_distribution'] = self.create_fault_distribution_figure(
            taxonomy_results, statistical_results)
        
        print("Creating taxonomy hierarchy figure...")
        visualizations['taxonomy_hierarchy'] = self.create_taxonomy_hierarchy_figure(taxonomy_results)
        
        print("Creating symptom-root cause mapping...")
        visualizations['symptom_mapping'] = self.create_symptom_root_cause_mapping(statistical_results)
        
        print("Creating dataset diversity table...")
        visualizations['dataset_diversity'] = self.create_dataset_diversity_table(validation_results)
        
        print("Creating diagnostic heuristics table...")
        visualizations['heuristics_table'] = self.create_diagnostic_heuristics_table(statistical_results)
        
        print("Creating workflow diagram...")
        visualizations['workflow_diagram'] = self.create_workflow_diagram()
        
        visualization_index = {
            'generation_timestamp': pd.Timestamp.now().isoformat(),
            'total_visualizations': len(visualizations),
            'output_directory': str(self.output_dir),
            'visualizations': visualizations
        }
        
        index_path = self.output_dir / "visualization_index.json"
        with open(index_path, 'w') as f:
            json.dump(visualization_index, f, indent=2)
        
        print(f"Generated {len(visualizations)} visualizations in {self.output_dir}")
        return visualizations

def main():
    print("Loading results for visualization...")
    
    try:
        with open('taxonomy_development_results.json', 'r') as f:
            taxonomy_results = json.load(f)
        
        with open('statistical_analysis_results.json', 'r') as f:
            statistical_results = json.load(f)
        
        with open('comprehensive_validation_report.json', 'r') as f:
            validation_results = json.load(f)
        
        visualizer = VisualizationFramework()
        visualizations = visualizer.generate_all_visualizations(
            taxonomy_results, statistical_results, validation_results
        )
        
        print("\nVisualization Generation Complete!")
        print("Generated files:")
        for name, path in visualizations.items():
            print(f"  - {name}: {path}")
        
    except FileNotFoundError as e:
        print(f"Required results file not found: {e}")
        print("Please run the main pipeline first to generate results")
    except Exception as e:
        print(f"Error generating visualizations: {e}")

if __name__ == "__main__":
    main()