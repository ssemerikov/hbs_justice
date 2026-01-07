#!/usr/bin/env python3
"""
CLI Entry Point for Bibliometric Analysis Pipeline

Usage:
    python run_pipeline.py                    # Run full pipeline
    python run_pipeline.py --fast             # Skip topic modeling and NLP
    python run_pipeline.py --config custom.yaml
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import AnalysisPipeline


def main():
    parser = argparse.ArgumentParser(
        description='Bibliometric Analysis Pipeline for Multilingual Justice Research'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )

    parser.add_argument(
        '--fast', '-f',
        action='store_true',
        help='Fast mode: skip topic modeling and NLP analysis'
    )

    parser.add_argument(
        '--skip-topics',
        action='store_true',
        help='Skip topic modeling (LDA and BERTopic)'
    )

    parser.add_argument(
        '--skip-nlp',
        action='store_true',
        help='Skip NLP analysis (NER, embeddings, etc.)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output directory (overrides config)'
    )

    args = parser.parse_args()

    # Print banner
    print("""
╔════════════════════════════════════════════════════════════════╗
║  Bibliometric Analysis Pipeline                                 ║
║  Multilingual Repertoires & Linguistic Justice in Education    ║
╚════════════════════════════════════════════════════════════════╝
    """)

    # Initialize pipeline
    pipeline = AnalysisPipeline(args.config)

    # Override output directory if specified
    if args.output:
        pipeline.base_dir = Path(args.output)
        pipeline._setup_directories()

    # Determine what to skip
    skip_topics = args.skip_topics or args.fast
    skip_nlp = args.skip_nlp or args.fast

    if args.fast:
        print("Running in FAST mode (skipping topic modeling and NLP)")

    # Run pipeline
    try:
        results = pipeline.run(
            skip_topics=skip_topics,
            skip_nlp=skip_nlp
        )

        # Print summary
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)

        stats = results.get('bibliometrics', {}).get('descriptive_stats', {})
        print(f"\nDataset: {stats.get('total_records', 'N/A')} publications")
        print(f"Authors: {stats.get('unique_authors', 'N/A')}")
        print(f"Sources: {stats.get('unique_sources', 'N/A')}")

        print(f"\nOutputs saved to: {pipeline.base_dir}")
        print(f"  - Data: {pipeline.base_dir / 'data'}")
        print(f"  - Figures: {pipeline.base_dir / 'figures'}")
        print(f"  - Networks: {pipeline.base_dir / 'networks'}")
        print(f"  - Reports: {pipeline.base_dir / 'reports'}")
        print(f"  - Paper: {pipeline.base_dir / 'paper'}")

        return 0

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
