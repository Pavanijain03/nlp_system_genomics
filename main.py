"""
Main Pipeline: Genomic Text Curation & Topic Grouping
======================================================

Complete NLP pipeline for extracting structured information from
genetics-related texts and grouping them into topics.

Usage:
    python main.py
"""

import sys
import os
from datetime import datetime

# Import our modules
from nlp_pipeline import process_corpus
from topic_modeling import analyze_topics, create_visualizations


def print_banner():
    """Print welcome banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════╗
    ║   Genomic Text Curation & Topic Grouping System          ║
    ║   NLP Pipeline for Genetics Research                      ║
    ╚═══════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_pipeline(input_file='texts.csv', n_topics=5, output_dir='results'):
    """Run complete NLP pipeline."""
    
    print_banner()
    
    start_time = datetime.now()
    print(f"Pipeline started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ Created output directory: {output_dir}\n")
    
    # Step 1: Entity Extraction
    print("="*70)
    print("STEP 1: ENTITY & RELATION EXTRACTION")
    print("="*70)
    
    try:
        results, triples, stats = process_corpus(input_file, output_dir)
        print(f"\n✓ Entity extraction completed successfully!")
        print(f"  - Extracted {stats['total_variants']} variants")
        print(f"  - Extracted {stats['total_genes']} genes")
        print(f"  - Extracted {stats['total_diseases']} diseases")
        print(f"  - Found {stats['total_relations']} relations")
        print(f"  - Created {stats['total_triples']} entity triples")
    except Exception as e:
        print(f"\n✗ Error in entity extraction: {e}")
        return False
    
    # Step 2: Topic Modeling
    print("\n" + "="*70)
    print("STEP 2: TOPIC MODELING & CLUSTERING")
    print("="*70)
    
    try:
        results_df, topic_info, modeler = analyze_topics(
            input_file, 
            n_topics=n_topics, 
            output_dir=output_dir
        )
        print(f"\n✓ Topic modeling completed successfully!")
    except Exception as e:
        print(f"\n✗ Error in topic modeling: {e}")
        return False
    
    # Step 3: Visualization
    print("\n" + "="*70)
    print("STEP 3: VISUALIZATION GENERATION")
    print("="*70)
    
    try:
        create_visualizations(results_df, topic_info, output_dir)
        print(f"\n✓ Visualizations generated successfully!")
    except Exception as e:
        print(f"\n✗ Error in visualization: {e}")
        return False
    
    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "="*70)
    print("PIPELINE SUMMARY")
    print("="*70)
    
    print(f"\n📊 Processing Statistics:")
    print(f"   - Total texts processed: {len(results_df)}")
    print(f"   - Number of topics: {n_topics}")
    print(f"   - Total entities: {stats['total_variants'] + stats['total_genes'] + stats['total_diseases']}")
    print(f"   - Total triples: {stats['total_triples']}")
    print(f"   - Processing time: {duration:.2f} seconds")
    
    print(f"\n📁 Output Files (in '{output_dir}/'):")
    output_files = [
        "curated_results.json - Complete entity extraction results",
        "extracted_triples.csv - Entity-relation-entity triples",
        "extraction_stats.json - Extraction statistics",
        "topic_assignments.csv - Topic labels for each text",
        "topic_info.json - Detailed topic information",
        "topic_analysis.png - Topic distribution visualizations",
        "topic_keywords.png - Keywords visualization"
    ]
    
    for file_desc in output_files:
        print(f"   ✓ {file_desc}")
    
    print(f"\n🎉 Pipeline completed successfully!")
    print(f"   Duration: {duration:.2f} seconds")
    print(f"   Finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    return True


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='NLP Pipeline for Genomic Text Curation'
    )
    parser.add_argument(
        '--input', 
        type=str, 
        default='texts.csv',
        help='Input CSV file with texts (default: texts.csv)'
    )
    parser.add_argument(
        '--topics', 
        type=int, 
        default=5,
        help='Number of topics for clustering (default: 5)'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default='results',
        help='Output directory (default: results)'
    )
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"✗ Error: Input file '{args.input}' not found!")
        print(f"   Please ensure the file exists and try again.")
        sys.exit(1)
    
    # Run pipeline
    success = run_pipeline(
        input_file=args.input,
        n_topics=args.topics,
        output_dir=args.output
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

