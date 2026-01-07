"""
Pipeline Orchestration Module

Coordinates all analysis steps and generates outputs.
"""

import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from .parsers.wos_parser import WoSParser
from .preprocessing.cleaner import DataCleaner
from .analysis.bibliometrics import BibliometricAnalyzer
from .analysis.networks import NetworkAnalyzer
from .analysis.topics import TopicModeler
from .analysis.nlp import NLPAnalyzer
from .analysis.temporal import TemporalAnalyzer
from .visualization.plots import PlotGenerator
from .visualization.networks_viz import NetworkVisualizer
from .visualization.maps import GeoVisualizer
from .paper.latex_generator import LaTeXGenerator


class AnalysisPipeline:
    """Main pipeline for bibliometric analysis."""

    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize pipeline.

        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.base_dir = Path(self.config.get('output', {}).get('base_dir', 'outputs'))
        self.results = {}
        self.df = None
        self.networks = {}

        # Create output directories
        self._setup_directories()

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        else:
            print(f"Config file not found: {config_path}, using defaults")
            return self._default_config()

    def _default_config(self) -> Dict:
        """Return default configuration."""
        return {
            'data': {
                'wos_files': [
                    'data/WoS_MultilingualJustice_Education_20250612_batch1.txt',
                    'data/WoS_MultilingualJustice_Education_20250612_batch2.txt',
                    'data/WoS_MultilingualJustice_Education_20250612_batch3.txt',
                    'data/WoS_MultilingualJustice_Education_20250612_batch4.txt',
                ]
            },
            'analysis': {
                'min_keyword_freq': 5,
                'min_cocitation': 3,
                'lda_topics_range': [5, 20],
                'random_seed': 42
            },
            'output': {
                'base_dir': 'outputs',
                'figure_dpi': 300
            }
        }

    def _setup_directories(self):
        """Create output directory structure."""
        dirs = [
            self.base_dir / 'data',
            self.base_dir / 'figures' / 'bibliometric',
            self.base_dir / 'figures' / 'networks',
            self.base_dir / 'figures' / 'topics',
            self.base_dir / 'figures' / 'temporal',
            self.base_dir / 'networks',
            self.base_dir / 'reports',
            self.base_dir / 'models' / 'lda_model',
            self.base_dir / 'models' / 'word2vec_model',
            self.base_dir / 'paper' / 'figures',
            self.base_dir / 'paper' / 'tables',
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def run(self, skip_topics: bool = False, skip_nlp: bool = False) -> Dict:
        """
        Run the full analysis pipeline.

        Args:
            skip_topics: Skip topic modeling (faster)
            skip_nlp: Skip NLP analysis (faster)

        Returns:
            Dictionary with all results
        """
        start_time = datetime.now()
        print(f"Starting analysis pipeline at {start_time}")
        print("=" * 60)

        # Step 1: Parse data
        print("\n[1/9] Parsing WoS data...")
        self._parse_data()

        # Step 2: Clean data
        print("\n[2/9] Cleaning data...")
        self._clean_data()

        # Step 3: Bibliometric analysis
        print("\n[3/9] Running bibliometric analysis...")
        self._run_bibliometrics()

        # Step 4: Network analysis
        print("\n[4/9] Building and analyzing networks...")
        self._run_networks()

        # Step 5: Topic modeling
        if not skip_topics:
            print("\n[5/9] Running topic modeling...")
            self._run_topics()
        else:
            print("\n[5/9] Skipping topic modeling...")
            self.results['topics'] = {'skipped': True}

        # Step 6: NLP analysis
        if not skip_nlp:
            print("\n[6/9] Running NLP analysis...")
            self._run_nlp()
        else:
            print("\n[6/9] Skipping NLP analysis...")
            self.results['nlp'] = {'skipped': True}

        # Step 7: Temporal analysis
        print("\n[7/9] Running temporal analysis...")
        self._run_temporal()

        # Step 8: Generate visualizations
        print("\n[8/9] Generating visualizations...")
        self._generate_visualizations()

        # Step 9: Generate paper
        print("\n[9/9] Generating LaTeX paper...")
        self._generate_paper()

        # Save results
        self._save_results()

        end_time = datetime.now()
        duration = end_time - start_time
        print("\n" + "=" * 60)
        print(f"Pipeline completed in {duration}")
        print(f"Results saved to: {self.base_dir}")

        return self.results

    def _parse_data(self):
        """Parse WoS files."""
        wos_files = self.config.get('data', {}).get('wos_files', [])

        parser = WoSParser(wos_files)
        self.df = parser.parse_all()
        stats = parser.get_statistics()

        print(f"  Parsed {stats['total_records']} records from {stats['files_processed']} files")

        self.results['parsing'] = stats

    def _clean_data(self):
        """Clean and preprocess data."""
        cleaner = DataCleaner(self.df)
        self.df = cleaner.clean_all()
        report = cleaner.get_cleaning_report()

        # Export cleaned data
        cleaner.export_cleaned_data(self.base_dir / 'data')

        print(f"  {report['records_final']} records after cleaning")

        self.results['cleaning'] = report

    def _run_bibliometrics(self):
        """Run bibliometric analysis."""
        analyzer = BibliometricAnalyzer(self.df)
        self.results['bibliometrics'] = analyzer.run_all_analyses()

        stats = self.results['bibliometrics'].get('descriptive_stats', {})
        print(f"  Total records: {stats.get('total_records', 'N/A')}")
        print(f"  Unique authors: {stats.get('unique_authors', 'N/A')}")
        print(f"  Year range: {stats.get('date_range', {})}")

    def _run_networks(self):
        """Run network analysis."""
        config = self.config.get('analysis', {})
        analyzer = NetworkAnalyzer(self.df, config)
        self.results['networks'] = analyzer.run_all_analyses()
        self.networks = analyzer.networks

        for name, network in self.networks.items():
            print(f"  {name}: {network.number_of_nodes()} nodes, {network.number_of_edges()} edges")

    def _run_topics(self):
        """Run topic modeling."""
        config = {
            'lda_min_topics': self.config.get('analysis', {}).get('lda_topics_range', [5, 20])[0],
            'lda_max_topics': self.config.get('analysis', {}).get('lda_topics_range', [5, 20])[1],
            'random_seed': self.config.get('analysis', {}).get('random_seed', 42)
        }

        modeler = TopicModeler(self.df, config)
        self.results['topics'] = modeler.run_all_analyses()

        if 'lda' in self.results['topics']:
            lda = self.results['topics']['lda']
            print(f"  Optimal topics: {lda.get('optimal_k', 'N/A')}")
            print(f"  Best coherence: {lda.get('best_coherence', 'N/A')}")

            # Save LDA model
            modeler.save_model(self.base_dir / 'models' / 'lda_model')

            # Generate pyLDAvis
            ldavis_path = self.base_dir / 'topics' / 'ldavis.html'
            ldavis_path.parent.mkdir(parents=True, exist_ok=True)
            if modeler.generate_pyldavis_html(str(ldavis_path)):
                print(f"  PyLDAvis saved to {ldavis_path}")

    def _run_nlp(self):
        """Run NLP analysis."""
        config = self.config.get('nlp', {})
        analyzer = NLPAnalyzer(self.df, config)
        self.results['nlp'] = analyzer.run_all_analyses()

        if 'entities' in self.results['nlp']:
            entities = self.results['nlp']['entities']
            print(f"  Organizations found: {entities.get('ORG', {}).get('total_unique', 'N/A')}")
            print(f"  Locations found: {entities.get('GPE', {}).get('total_unique', 'N/A')}")

        # Save Word2Vec model
        analyzer.save_model(self.base_dir / 'models' / 'word2vec_model')

    def _run_temporal(self):
        """Run temporal analysis."""
        config = self.config.get('analysis', {})
        analyzer = TemporalAnalyzer(self.df, config)
        self.results['temporal'] = analyzer.run_all_analyses()

        if 'bursts' in self.results['temporal']:
            bursts = self.results['temporal']['bursts']
            print(f"  Current bursts: {len(bursts.get('current_bursts', []))}")

    def _generate_visualizations(self):
        """Generate all visualizations."""
        output_config = self.config.get('output', {})

        # Create output directories
        bibliometric_dir = self.base_dir / 'figures' / 'bibliometric'
        topics_dir = self.base_dir / 'figures' / 'topics'
        temporal_dir = self.base_dir / 'figures' / 'temporal'
        networks_dir = self.base_dir / 'figures' / 'networks'

        for d in [bibliometric_dir, topics_dir, temporal_dir, networks_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Bibliometric plots (PRISMA, trends, journals, authors, countries, citations)
        plot_gen = PlotGenerator(bibliometric_dir, output_config)

        # Generate bibliometric figures
        if 'descriptive_stats' in self.results.get('bibliometrics', {}):
            plot_gen.plot_prisma_diagram(self.results['bibliometrics']['descriptive_stats'])
        if 'publication_trends' in self.results.get('bibliometrics', {}):
            plot_gen.plot_publication_trends(self.results['bibliometrics']['publication_trends'])
        if 'bradford_analysis' in self.results.get('bibliometrics', {}):
            plot_gen.plot_top_journals(self.results['bibliometrics']['bradford_analysis'])
        if 'lotka_analysis' in self.results.get('bibliometrics', {}):
            plot_gen.plot_top_authors(self.results['bibliometrics']['lotka_analysis'])
        if 'geographic_analysis' in self.results.get('bibliometrics', {}):
            plot_gen.plot_country_distribution(self.results['bibliometrics']['geographic_analysis'])
        if 'citation_analysis' in self.results.get('bibliometrics', {}):
            plot_gen.plot_citation_distribution(self.results['bibliometrics']['citation_analysis'])

        # Topic plots
        topics_gen = PlotGenerator(topics_dir, output_config)
        if 'lda' in self.results.get('topics', {}):
            topics_gen.plot_topic_distribution(self.results['topics']['lda'])

        # Temporal plots (strategic diagram, bursts, evolution)
        temporal_gen = PlotGenerator(temporal_dir, output_config)
        if 'strategic_diagram' in self.results.get('temporal', {}):
            temporal_gen.plot_strategic_diagram(self.results['temporal']['strategic_diagram'])
        if 'bursts' in self.results.get('temporal', {}):
            temporal_gen.plot_keyword_bursts(self.results['temporal']['bursts'])
        if 'thematic_evolution' in self.results.get('temporal', {}):
            temporal_gen.plot_thematic_evolution(self.results['temporal']['thematic_evolution'])

        # Interactive networks (to outputs/networks/)
        net_viz = NetworkVisualizer(self.base_dir / 'networks')
        net_viz.generate_all_networks(self.networks)

        # Geographic maps (stay in bibliometric)
        if 'geographic_analysis' in self.results.get('bibliometrics', {}):
            map_viz = GeoVisualizer(bibliometric_dir)
            map_viz.generate_all_maps(
                self.results['bibliometrics']['geographic_analysis'],
                self.df
            )

        print("  Visualizations generated to organized directories")

    def _generate_paper(self):
        """Generate LaTeX paper."""
        generator = LaTeXGenerator(
            self.results,
            self.config,
            self.base_dir / 'paper'
        )
        paper_path = generator.generate_paper()
        print(f"  Paper generated: {paper_path}")

        # Try to compile PDF
        pdf_path = generator.compile_pdf()
        if pdf_path:
            print(f"  PDF compiled: {pdf_path}")

    def _save_results(self):
        """Save results to JSON."""
        # Convert non-serializable objects
        results_serializable = self._make_serializable(self.results)

        output_path = self.base_dir / 'reports' / 'analysis_results.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_serializable, f, indent=2, default=str)

        print(f"  Results saved: {output_path}")

        # Generate summary markdown report
        self._generate_summary_report()

    def _make_serializable(self, obj):
        """Convert object to JSON-serializable format."""
        import numpy as np

        if isinstance(obj, dict):
            # Convert keys to strings if they're numpy types
            return {
                str(k) if isinstance(k, (np.integer, np.floating)) else k:
                self._make_serializable(v) for k, v in obj.items()
            }
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, (pd.DataFrame, pd.Series)):
            return obj.to_dict()
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, '__dict__') and not isinstance(obj, type):
            return str(obj)
        else:
            return obj

    def _generate_summary_report(self):
        """Generate markdown summary report."""
        stats = self.results.get('bibliometrics', {}).get('descriptive_stats', {})
        trends = self.results.get('bibliometrics', {}).get('publication_trends', {})
        bradford = self.results.get('bibliometrics', {}).get('bradford_analysis', {})
        lotka = self.results.get('bibliometrics', {}).get('lotka_analysis', {})

        report = f"""# Analysis Summary Report

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Dataset Overview

- **Total records**: {stats.get('total_records', 'N/A')}
- **Year range**: {stats.get('date_range', {}).get('min', 'N/A')} - {stats.get('date_range', {}).get('max', 'N/A')}
- **Unique authors**: {stats.get('unique_authors', 'N/A')}
- **Unique sources**: {stats.get('unique_sources', 'N/A')}
- **Unique countries**: {stats.get('unique_countries', 'N/A')}

## Citation Statistics

- **Total citations**: {stats.get('citation_stats', {}).get('total_citations', 'N/A')}
- **Mean citations**: {stats.get('citation_stats', {}).get('mean_citations', 'N/A')}
- **Median citations**: {stats.get('citation_stats', {}).get('median_citations', 'N/A')}

## Publication Trends

- **Mean growth rate**: {trends.get('mean_growth_rate', 'N/A')}%
- **Doubling time**: {trends.get('doubling_time_years', 'N/A')} years

## Top Journals (Bradford Zone 1)

"""
        for i, j in enumerate(bradford.get('core_journals', [])[:10], 1):
            report += f"{i}. {j['journal']} ({j['articles']} articles)\n"

        report += "\n## Top Authors\n\n"
        for i, a in enumerate(lotka.get('top_authors', [])[:10], 1):
            report += f"{i}. {a['author']} ({a['publications']} publications)\n"

        if 'lda' in self.results.get('topics', {}):
            lda = self.results['topics']['lda']
            report += f"\n## Topic Modeling\n\n"
            report += f"- **Optimal topics**: {lda.get('optimal_k', 'N/A')}\n"
            report += f"- **Best coherence**: {lda.get('best_coherence', 'N/A')}\n\n"

            report += "### Topics\n\n"
            for t in lda.get('topics', []):
                report += f"**Topic {t['topic_id']}**: {', '.join(t['top_words'][:5])}\n"

        output_path = self.base_dir / 'reports' / 'summary_statistics.md'
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"  Summary report: {output_path}")


def run_pipeline(config_path: str = 'config.yaml', **kwargs) -> Dict:
    """
    Convenience function to run the pipeline.

    Args:
        config_path: Path to configuration file
        **kwargs: Additional arguments passed to pipeline.run()

    Returns:
        Results dictionary
    """
    pipeline = AnalysisPipeline(config_path)
    return pipeline.run(**kwargs)
