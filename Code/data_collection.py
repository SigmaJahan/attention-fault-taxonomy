import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import re
from typing import List, Dict, Any
import json

class ABNNFaultCollector:
    def __init__(self, github_token: str = None):
        self.github_token = github_token
        self.attention_keywords = ['attention', 'attn', 'self-attention', 'multihead', 'transformer']
        self.classic_dnn_keywords = ['conv', 'cnn', 'convolution', 'convs', 'convnet', 'conv2d', 'rnn', 'lstm', 'gru', 'recurrent', 'bilstm', 'brnn']
        self.frameworks = ['pytorch', 'tensorflow', 'keras', 'jax', 'huggingface', 'transformers', 'flash-attention']
        self.start_date = datetime(2021, 1, 1)
        self.end_date = datetime(2024, 12, 31)
        
    def collect_github_issues(self, keywords: List[str], max_per_keyword: int = 200) -> List[Dict]:
        artifacts = []
        headers = {'Authorization': f'token {self.github_token}'} if self.github_token else {}
        
        for keyword in keywords:
            for framework in self.frameworks:
                query = f'{keyword} {framework} language:python type:issue state:closed'
                url = 'https://api.github.com/search/issues'
                params = {
                    'q': query,
                    'sort': 'created',
                    'order': 'desc',
                    'per_page': 100
                }
                
                page = 1
                collected = 0
                
                while collected < max_per_keyword and page <= 10:
                    params['page'] = page
                    response = requests.get(url, headers=headers, params=params)
                    
                    if response.status_code != 200:
                        time.sleep(60)
                        continue
                        
                    data = response.json()
                    issues = data.get('items', [])
                    
                    if not issues:
                        break
                        
                    for issue in issues:
                        created_date = datetime.fromisoformat(issue['created_at'].replace('Z', '+00:00'))
                        if self.start_date <= created_date.replace(tzinfo=None) <= self.end_date:
                            artifact = {
                                'source': 'github',
                                'id': issue['id'],
                                'title': issue['title'],
                                'body': issue['body'] or '',
                                'url': issue['html_url'],
                                'created_at': issue['created_at'],
                                'state': issue['state'],
                                'keyword': keyword,
                                'framework': framework,
                                'repository': issue['repository_url'].split('/')[-1] if 'repository_url' in issue else '',
                                'labels': [label['name'] for label in issue.get('labels', [])]
                            }
                            artifacts.append(artifact)
                            collected += 1
                            
                    page += 1
                    time.sleep(1)
                    
        return artifacts
    
    def collect_stackoverflow_posts(self, keywords: List[str], max_per_keyword: int = 100) -> List[Dict]:
        artifacts = []
        base_url = 'https://api.stackexchange.com/2.3/search/advanced'
        
        for keyword in keywords:
            params = {
                'q': keyword,
                'tagged': 'python;machine-learning',
                'site': 'stackoverflow',
                'filter': 'withbody',
                'sort': 'votes',
                'order': 'desc',
                'pagesize': 100,
                'fromdate': int(self.start_date.timestamp()),
                'todate': int(self.end_date.timestamp())
            }
            
            response = requests.get(base_url, params=params)
            if response.status_code == 200:
                data = response.json()
                
                for item in data.get('items', [])[:max_per_keyword]:
                    if item.get('score', 0) >= 5 and item.get('is_answered', False):
                        artifact = {
                            'source': 'stackoverflow',
                            'id': item['question_id'],
                            'title': item['title'],
                            'body': item['body'],
                            'url': item['link'],
                            'created_at': datetime.fromtimestamp(item['creation_date']).isoformat(),
                            'score': item['score'],
                            'keyword': keyword,
                            'tags': item.get('tags', []),
                            'is_answered': item['is_answered']
                        }
                        artifacts.append(artifact)
            
            time.sleep(1)
            
        return artifacts
    
    def collect_huggingface_discussions(self, keywords: List[str]) -> List[Dict]:
        artifacts = []
        base_url = 'https://huggingface.co/api/discussions'
        
        for keyword in keywords:
            params = {
                'search': keyword,
                'status': 'closed',
                'limit': 100
            }
            
            try:
                response = requests.get(base_url, params=params)
                if response.status_code == 200:
                    discussions = response.json()
                    
                    for discussion in discussions:
                        if len(discussion.get('messages', [])) >= 2:
                            artifact = {
                                'source': 'huggingface',
                                'id': discussion['id'],
                                'title': discussion['title'],
                                'body': discussion.get('content', ''),
                                'url': f"https://huggingface.co/{discussion['repo']}/discussions/{discussion['num']}",
                                'created_at': discussion['created_at'],
                                'keyword': keyword,
                                'repo': discussion['repo'],
                                'status': discussion['status'],
                                'num_messages': len(discussion.get('messages', []))
                            }
                            artifacts.append(artifact)
            except:
                continue
                
            time.sleep(1)
            
        return artifacts
    
    def apply_fault_relevance_filter(self, artifacts: List[Dict]) -> List[Dict]:
        relevant_artifacts = []
        
        fault_indicators = [
            'error', 'bug', 'issue', 'problem', 'fail', 'crash', 'exception',
            'runtimeerror', 'valueerror', 'typeerror', 'attributeerror',
            'incorrect', 'wrong', 'unexpected', 'broken', 'not working'
        ]
        
        attention_indicators = [
            'attention', 'attn', 'self-attention', 'multi-head', 'multihead',
            'transformer', 'bert', 'gpt', 'llama', 't5', 'attention mask',
            'qkv', 'query', 'key', 'value', 'softmax', 'attention score'
        ]
        
        for artifact in artifacts:
            text = (artifact.get('title', '') + ' ' + artifact.get('body', '')).lower()
            
            has_fault = any(indicator in text for indicator in fault_indicators)
            has_attention = any(indicator in text for indicator in attention_indicators)
            
            if has_fault and has_attention:
                relevant_artifacts.append(artifact)
                
        return relevant_artifacts
    
    def apply_content_sufficiency_filter(self, artifacts: List[Dict]) -> List[Dict]:
        sufficient_artifacts = []
        
        for artifact in artifacts:
            text = artifact.get('title', '') + ' ' + artifact.get('body', '')
            
            has_code = bool(re.search(r'```|`[^`]+`|\bdef\b|\bclass\b|\bimport\b', text))
            has_error_msg = bool(re.search(r'error:|exception:|traceback|stack trace', text, re.IGNORECASE))
            has_description = len(text.split()) > 20
            
            if has_code or has_error_msg or has_description:
                sufficient_artifacts.append(artifact)
                
        return sufficient_artifacts
    
    def remove_duplicates(self, artifacts: List[Dict]) -> List[Dict]:
        seen_titles = set()
        unique_artifacts = []
        
        for artifact in artifacts:
            title_normalized = re.sub(r'\W+', ' ', artifact.get('title', '').lower()).strip()
            
            if title_normalized not in seen_titles and len(title_normalized) > 5:
                seen_titles.add(title_normalized)
                unique_artifacts.append(artifact)
                
        return unique_artifacts
    
    def collect_abnn_faults(self) -> pd.DataFrame:
        print("Collecting GitHub issues...")
        github_artifacts = self.collect_github_issues(self.attention_keywords)
        
        print("Collecting Stack Overflow posts...")
        so_artifacts = self.collect_stackoverflow_posts(self.attention_keywords)
        
        print("Collecting Hugging Face discussions...")
        hf_artifacts = self.collect_huggingface_discussions(self.attention_keywords)
        
        all_artifacts = github_artifacts + so_artifacts + hf_artifacts
        print(f"Initial collection: {len(all_artifacts)} artifacts")
        
        print("Applying fault relevance filter...")
        relevant_artifacts = self.apply_fault_relevance_filter(all_artifacts)
        print(f"After fault relevance filter: {len(relevant_artifacts)} artifacts")
        
        print("Applying content sufficiency filter...")
        sufficient_artifacts = self.apply_content_sufficiency_filter(relevant_artifacts)
        print(f"After content sufficiency filter: {len(sufficient_artifacts)} artifacts")
        
        print("Removing duplicates...")
        unique_artifacts = self.remove_duplicates(sufficient_artifacts)
        print(f"Final unique artifacts: {len(unique_artifacts)} artifacts")
        
        return pd.DataFrame(unique_artifacts)
    
    def collect_classic_dnn_faults(self) -> pd.DataFrame:
        print("Collecting classic DNN faults for validation...")
        github_artifacts = self.collect_github_issues(self.classic_dnn_keywords, max_per_keyword=150)
        so_artifacts = self.collect_stackoverflow_posts(self.classic_dnn_keywords, max_per_keyword=75)
        
        all_artifacts = github_artifacts + so_artifacts
        relevant_artifacts = self.apply_fault_relevance_filter(all_artifacts)
        sufficient_artifacts = self.apply_content_sufficiency_filter(relevant_artifacts)
        unique_artifacts = self.remove_duplicates(sufficient_artifacts)
        
        print(f"Classic DNN faults collected: {len(unique_artifacts)} artifacts")
        return pd.DataFrame(unique_artifacts)

def main():
    collector = ABNNFaultCollector()
    
    abnn_faults = collector.collect_abnn_faults()
    abnn_faults.to_csv('abnn_faults_dataset.csv', index=False)
    
    classic_faults = collector.collect_classic_dnn_faults()
    classic_faults.to_csv('classic_dnn_faults_dataset.csv', index=False)
    
    print(f"ABNN faults saved: {len(abnn_faults)} records")
    print(f"Classic DNN faults saved: {len(classic_faults)} records")

if __name__ == "__main__":
    main()