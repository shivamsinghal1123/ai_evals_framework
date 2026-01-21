#!/usr/bin/env python3
"""
Output Configuration Demo
=========================

This script demonstrates different output configurations for the 
generative evaluation workflow.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def demo_output_configurations():
    """Demonstrate different output configuration options."""
    
    print("GENERATIVE EVALUATION - OUTPUT CONFIGURATION DEMO")
    print("=" * 60)
    
    print("\nAvailable Configuration Options:")
    print("1. CSV Export Only (default)")
    print("2. JSON Export Only") 
    print("3. Both CSV and JSON Export")
    print("4. No Export (memory only)")
    print("5. Custom Output Directory")
    
    print("\nTo configure output, modify these variables in the workflow:")
    print("""
# In tests/example_complete_generative_workflow.py, line ~310:

def main():
    # Configuration options - modify these to control output behavior
    ENABLE_CSV_EXPORT = True      # Set to False to disable CSV export
    ENABLE_JSON_EXPORT = False    # Set to True to enable JSON export
    OUTPUT_DIR = "results"        # Directory for output files
    """)
    
    print("\nCurrent Output Files Location:")
    current_dir = Path.cwd()
    csv_files = list(current_dir.glob("generative_evaluation_*.csv"))
    json_files = list(current_dir.glob("generative_evaluation_*.json"))
    
    if csv_files:
        print(f"\nCSV Files in current directory ({current_dir}):")
        for file in csv_files:
            stat = file.stat()
            print(f"  📄 {file.name} ({stat.st_size:,} bytes)")
    
    if json_files:
        print(f"\nJSON Files in current directory ({current_dir}):")
        for file in json_files:
            stat = file.stat()
            print(f"  📄 {file.name} ({stat.st_size:,} bytes)")
    
    # Check results directory
    results_dir = current_dir / "results"
    if results_dir.exists():
        result_files = list(results_dir.glob("generative_evaluation_*"))
        if result_files:
            print(f"\nFiles in results directory ({results_dir}):")
            for file in result_files:
                stat = file.stat()
                print(f"  📄 {file.name} ({stat.st_size:,} bytes)")
    
    print("\nConfiguration Examples:")
    print("""
# Example 1: CSV Export Only (default)
ENABLE_CSV_EXPORT = True
ENABLE_JSON_EXPORT = False
OUTPUT_DIR = "results"

# Example 2: JSON Export Only
ENABLE_CSV_EXPORT = False
ENABLE_JSON_EXPORT = True
OUTPUT_DIR = "results"

# Example 3: Both formats
ENABLE_CSV_EXPORT = True
ENABLE_JSON_EXPORT = True
OUTPUT_DIR = "evaluation_outputs"

# Example 4: No file export (memory only)
ENABLE_CSV_EXPORT = False
ENABLE_JSON_EXPORT = False
OUTPUT_DIR = "results"  # ignored when both exports disabled
""")
    
    print("\nOutput Directory Structure:")
    print("""
When exports are enabled, files are organized as:

{OUTPUT_DIR}/
├── generative_evaluation_summarization.csv
├── generative_evaluation_question_answering.csv
├── generative_evaluation_creative_writing.csv
├── generative_evaluation_summarization.json      (if JSON enabled)
├── generative_evaluation_question_answering.json (if JSON enabled)
└── generative_evaluation_creative_writing.json   (if JSON enabled)
""")
    
    print("\nFile Contents:")
    print("• CSV files: Flattened metrics in comma-separated format")
    print("• JSON files: Hierarchical metrics with full nested structure") 
    print("• Both include timestamps and metadata")
    print("• CSV format is better for spreadsheet analysis")
    print("• JSON format preserves full data structure for programmatic use")

if __name__ == "__main__":
    demo_output_configurations()