"""
NLP Pipeline for Genomic Text Curation and Topic Grouping
==========================================================

This pipeline extracts structured information from genetics-related texts
and groups them into topics for curation.
"""

import pandas as pd
import re
import json
from collections import defaultdict
from typing import List, Dict, Tuple, Set
import warnings
warnings.filterwarnings('ignore')


class GenomicEntityExtractor:
    """Extract genomic entities and relations from text."""
    
    def __init__(self):
        # Common gene symbols pattern (2-10 uppercase letters/numbers)
        self.gene_pattern = re.compile(r'\b([A-Z][A-Z0-9]{1,9})\b')
        
        # Variant patterns
        self.rs_variant_pattern = re.compile(r'rs\d+')
        self.cg_pattern = re.compile(r'cg\d+')  # methylation sites
        
        # Relation keywords
        self.relation_patterns = {
            'association': ['associated with', 'linked to', 'correlated with', 'related to'],
            'causation': ['causes', 'leads to', 'results in', 'triggers'],
            'risk': ['increases risk', 'risk factor', 'susceptibility', 'predispose'],
            'regulation': ['regulates', 'modulates', 'controls', 'affects', 'influences'],
            'expression': ['affects expression', 'regulates expression', 'expressed in'],
            'function': ['impairs function', 'enhances function', 'alters function']
        }
        
        # Disease/phenotype indicators
        self.disease_indicators = [
            'disease', 'disorder', 'syndrome', 'dementia', 'cancer', 'diabetes',
            'schizophrenia', 'depression', 'cognitive', 'pathology', 'dysfunction'
        ]
        
        # Common gene names in genetics studies
        self.known_genes = {
            'APOE', 'APP', 'PSEN1', 'PSEN2', 'BDNF', 'COMT', 'MTHFR', 'TNF',
            'CLU', 'BIN1', 'CR1', 'CD33', 'TREM2', 'SORL1', 'ABCA7', 'CD2AP',
            'EPHA1', 'MS4A6A', 'PICALM', 'PTK2B', 'CELF1', 'FADS1', 'CELSR2',
            'C9orf72', 'TOMM40', 'APOC1', 'PLD3', 'INPP5D', 'ABCA1', 'FERMT2',
            'KAT8', 'ZCWPW1', 'HLA', 'CTCF'
        }
        
    def extract_variants(self, text: str) -> List[str]:
        """Extract variant identifiers (rs numbers and CpG sites)."""
        rs_variants = self.rs_variant_pattern.findall(text)
        cg_sites = self.cg_pattern.findall(text)
        return list(set(rs_variants + cg_sites))
    
    def extract_genes(self, text: str) -> List[str]:
        """Extract gene symbols using pattern matching and known gene list."""
        # Find all potential gene symbols
        potential_genes = self.gene_pattern.findall(text)
        
        # Filter: keep if in known genes or surrounded by genetic context
        genes = []
        for gene in potential_genes:
            if gene in self.known_genes:
                genes.append(gene)
            elif len(gene) >= 3 and len(gene) <= 6:
                # Additional heuristics: check context
                if any(term in text.lower() for term in ['gene', 'protein', 'locus', 'expression']):
                    genes.append(gene)
        
        return list(set(genes))
    
    def extract_diseases(self, text: str) -> List[str]:
        """Extract disease/phenotype terms."""
        diseases = []
        text_lower = text.lower()
        
        # Look for disease indicators
        for indicator in self.disease_indicators:
            if indicator in text_lower:
                # Find capitalized phrases near the indicator
                pattern = r'([A-Z][a-z]+(?:\s+[A-Z]?[a-z]+)*\s+' + indicator + r')'
                matches = re.findall(pattern, text, re.IGNORECASE)
                diseases.extend(matches)
        
        # Common specific diseases
        common_diseases = [
            "Alzheimer's disease", "cardiovascular disease", "frontotemporal dementia",
            "amyotrophic lateral sclerosis", "schizophrenia", "depression",
            "cognitive decline", "cognitive function"
        ]
        
        for disease in common_diseases:
            if disease.lower() in text_lower:
                diseases.append(disease)
        
        return list(set([d.strip() for d in diseases]))
    
    def extract_relations(self, text: str) -> List[Dict[str, str]]:
        """Extract relations between entities."""
        relations = []
        text_lower = text.lower()
        
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                if pattern in text_lower:
                    # Find the sentence containing this relation
                    sentences = re.split(r'[.!?]', text)
                    for sentence in sentences:
                        if pattern in sentence.lower():
                            relations.append({
                                'type': relation_type,
                                'pattern': pattern,
                                'evidence_span': sentence.strip()
                            })
        
        return relations
    
    def extract_all(self, text: str, text_id: str) -> Dict:
        """Extract all entities and relations from a text."""
        variants = self.extract_variants(text)
        genes = self.extract_genes(text)
        diseases = self.extract_diseases(text)
        relations = self.extract_relations(text)
        
        # Create structured output
        result = {
            'text_id': text_id,
            'text': text,
            'entities': {
                'variants': variants,
                'genes': genes,
                'diseases': diseases
            },
            'relations': relations,
            'n_variants': len(variants),
            'n_genes': len(genes),
            'n_diseases': len(diseases),
            'n_relations': len(relations)
        }
        
        return result
    
    def extract_triples(self, text: str, text_id: str) -> List[Dict]:
        """Extract entity-relation-entity triples."""
        result = self.extract_all(text, text_id)
        triples = []
        
        variants = result['entities']['variants']
        genes = result['entities']['genes']
        diseases = result['entities']['diseases']
        relations = result['relations']
        
        # Create triples from combinations
        for rel in relations:
            for variant in variants:
                for gene in genes:
                    if variant in rel['evidence_span'] and gene in rel['evidence_span']:
                        triples.append({
                            'text_id': text_id,
                            'subject': variant,
                            'subject_type': 'variant',
                            'relation': rel['pattern'],
                            'relation_type': rel['type'],
                            'object': gene,
                            'object_type': 'gene',
                            'evidence_span': rel['evidence_span']
                        })
                
                for disease in diseases:
                    if variant in rel['evidence_span'] and disease.lower() in rel['evidence_span'].lower():
                        triples.append({
                            'text_id': text_id,
                            'subject': variant,
                            'subject_type': 'variant',
                            'relation': rel['pattern'],
                            'relation_type': rel['type'],
                            'object': disease,
                            'object_type': 'disease',
                            'evidence_span': rel['evidence_span']
                        })
            
            for gene in genes:
                for disease in diseases:
                    if gene in rel['evidence_span'] and disease.lower() in rel['evidence_span'].lower():
                        triples.append({
                            'text_id': text_id,
                            'subject': gene,
                            'subject_type': 'gene',
                            'relation': rel['pattern'],
                            'relation_type': rel['type'],
                            'object': disease,
                            'object_type': 'disease',
                            'evidence_span': rel['evidence_span']
                        })
        
        return triples


def process_corpus(input_file: str, output_dir: str = '.'):
    """Process entire corpus and save results."""
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} texts")
    
    extractor = GenomicEntityExtractor()
    
    # Process all texts
    print("\nExtracting entities and relations...")
    results = []
    all_triples = []
    
    for idx, row in df.iterrows():
        text_id = row['text_id']
        text = row['text']
        
        # Extract entities and relations
        result = extractor.extract_all(text, text_id)
        results.append(result)
        
        # Extract triples
        triples = extractor.extract_triples(text, text_id)
        all_triples.extend(triples)
        
        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(df)} texts...")
    
    print(f"\nExtraction complete!")
    print(f"Total entities extracted: {sum(r['n_variants'] + r['n_genes'] + r['n_diseases'] for r in results)}")
    print(f"Total relations found: {sum(r['n_relations'] for r in results)}")
    print(f"Total triples extracted: {len(all_triples)}")
    
    # Save results
    print(f"\nSaving results to {output_dir}/...")
    
    # Save full results as JSON
    with open(f'{output_dir}/curated_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save triples as CSV
    if all_triples:
        triples_df = pd.DataFrame(all_triples)
        triples_df.to_csv(f'{output_dir}/extracted_triples.csv', index=False)
    
    # Create summary statistics
    stats = {
        'total_texts': len(df),
        'texts_with_variants': sum(1 for r in results if r['n_variants'] > 0),
        'texts_with_genes': sum(1 for r in results if r['n_genes'] > 0),
        'texts_with_diseases': sum(1 for r in results if r['n_diseases'] > 0),
        'texts_with_relations': sum(1 for r in results if r['n_relations'] > 0),
        'total_variants': sum(r['n_variants'] for r in results),
        'total_genes': sum(r['n_genes'] for r in results),
        'total_diseases': sum(r['n_diseases'] for r in results),
        'total_relations': sum(r['n_relations'] for r in results),
        'total_triples': len(all_triples),
        'unique_variants': len(set(v for r in results for v in r['entities']['variants'])),
        'unique_genes': len(set(g for r in results for g in r['entities']['genes'])),
        'unique_diseases': len(set(d for r in results for d in r['entities']['diseases']))
    }
    
    with open(f'{output_dir}/extraction_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n=== Extraction Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Show sample results
    print("\n=== Sample Extracted Triples ===")
    for triple in all_triples[:5]:
        print(f"\n{triple['subject']} ({triple['subject_type']}) "
              f"--[{triple['relation']}]--> "
              f"{triple['object']} ({triple['object_type']})")
        print(f"Evidence: {triple['evidence_span']}")
    
    return results, all_triples, stats


if __name__ == '__main__':
    results, triples, stats = process_corpus('texts.csv')
    print("\n✓ Entity extraction complete!")

