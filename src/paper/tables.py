"""
LaTeX Table Formatting Module

Creates publication-ready LaTeX tables from analysis results.
"""

import pandas as pd
from typing import Dict, List, Optional


class TableFormatter:
    """Formats data as LaTeX tables."""

    def __init__(self):
        """Initialize table formatter."""
        pass

    def df_to_latex(
        self,
        df: pd.DataFrame,
        caption: str,
        label: str,
        columns: Optional[List[str]] = None,
        column_names: Optional[Dict[str, str]] = None,
        column_format: Optional[str] = None,
        max_rows: int = 20,
        escape: bool = True
    ) -> str:
        """
        Convert DataFrame to LaTeX table.

        Args:
            df: Input DataFrame
            caption: Table caption
            label: Table label for referencing
            columns: Columns to include (default: all)
            column_names: Mapping of column names to display names
            column_format: LaTeX column format string
            max_rows: Maximum rows to include
            escape: Escape special characters

        Returns:
            LaTeX table string
        """
        if columns:
            df = df[columns].copy()

        if column_names:
            df = df.rename(columns=column_names)

        df = df.head(max_rows)

        if not column_format:
            column_format = 'l' + 'r' * (len(df.columns) - 1)

        latex = df.to_latex(
            index=False,
            escape=escape,
            column_format=column_format,
            caption=caption,
            label=label,
            position='htbp'
        )

        # Add booktabs styling
        latex = latex.replace('\\toprule', '\\toprule')
        latex = latex.replace('\\midrule', '\\midrule')
        latex = latex.replace('\\bottomrule', '\\bottomrule')

        return latex

    def format_top_journals_table(self, bradford_data: Dict, n: int = 20) -> str:
        """Create table of top journals."""
        journals = bradford_data.get('core_journals', [])[:n]

        if not journals:
            return ""

        data = []
        for i, j in enumerate(journals, 1):
            data.append({
                'Rank': i,
                'Journal': j['journal'][:50],
                'Articles': j['articles']
            })

        df = pd.DataFrame(data)

        return self.df_to_latex(
            df,
            caption="Top Journals by Publication Count",
            label="tab:top_journals",
            column_format="rlr"
        )

    def format_top_authors_table(self, lotka_data: Dict, n: int = 20) -> str:
        """Create table of top authors."""
        authors = lotka_data.get('top_authors', [])[:n]

        if not authors:
            return ""

        data = []
        for i, a in enumerate(authors, 1):
            data.append({
                'Rank': i,
                'Author': a['author'][:40],
                'Publications': a['publications']
            })

        df = pd.DataFrame(data)

        return self.df_to_latex(
            df,
            caption="Most Productive Authors",
            label="tab:top_authors",
            column_format="rlr"
        )

    def format_most_cited_table(self, citation_data: Dict, n: int = 20) -> str:
        """Create table of most cited papers."""
        papers = citation_data.get('most_cited_papers', [])[:n]

        if not papers:
            return ""

        data = []
        for i, p in enumerate(papers, 1):
            # Get first author
            authors = p.get('authors_full', '')
            if authors:
                first_author = authors.split('\n')[0][:25]
            else:
                first_author = 'N/A'

            data.append({
                'Rank': i,
                'Authors': first_author,
                'Year': int(p.get('pub_year', 0)) if p.get('pub_year') else 'N/A',
                'Title': str(p.get('title', ''))[:45] + '...',
                'Citations': int(p.get('times_cited', 0))
            })

        df = pd.DataFrame(data)

        return self.df_to_latex(
            df,
            caption="Most Cited Publications",
            label="tab:most_cited",
            column_format="rllpr"
        )

    def format_topic_table(self, topic_data: Dict) -> str:
        """Create table of topics with keywords."""
        topics = topic_data.get('topics', [])

        if not topics:
            return ""

        data = []
        for t in topics:
            data.append({
                'Topic': f"T{t['topic_id']}",
                'Top Keywords': ', '.join(t['top_words'][:6]),
                'Prevalence (\\%)': topic_data['topic_prevalence'].get(t['topic_id'], 0)
            })

        df = pd.DataFrame(data)

        return self.df_to_latex(
            df,
            caption="Topic Model Summary: Top Keywords and Prevalence",
            label="tab:topics",
            column_format="llr",
            escape=False
        )

    def format_country_table(self, geo_data: Dict, n: int = 20) -> str:
        """Create table of country distribution."""
        country_dist = geo_data.get('country_distribution', {})

        if not country_dist:
            return ""

        data = []
        total = sum(country_dist.values())
        for i, (country, count) in enumerate(list(country_dist.items())[:n], 1):
            data.append({
                'Rank': i,
                'Country': country,
                'Publications': count,
                'Percentage': f"{count/total*100:.1f}\\%"
            })

        df = pd.DataFrame(data)

        return self.df_to_latex(
            df,
            caption="Geographic Distribution of Publications",
            label="tab:countries",
            column_format="rlrr",
            escape=False
        )

    def format_emerging_keywords_table(self, trend_data: Dict) -> str:
        """Create table of emerging keywords."""
        emerging = trend_data.get('emerging_keywords', [])[:15]

        if not emerging:
            return ""

        data = []
        for kw in emerging:
            data.append({
                'Keyword': kw['keyword'][:30],
                'Early': kw['early_count'],
                'Recent': kw['recent_count'],
                'Growth (\\%)': f"{kw['growth_percent']:.0f}"
            })

        df = pd.DataFrame(data)

        return self.df_to_latex(
            df,
            caption="Emerging Keywords (Highest Growth)",
            label="tab:emerging",
            column_format="lrrr",
            escape=False
        )

    def format_corpus_overview_table(self, stats: Dict) -> str:
        """Create corpus overview table."""
        data = [
            ('Total publications', stats.get('total_records', 'N/A')),
            ('Publication period', f"{stats.get('date_range', {}).get('min', 'N/A')}--{stats.get('date_range', {}).get('max', 'N/A')}"),
            ('Unique authors', stats.get('unique_authors', 'N/A')),
            ('Unique sources', stats.get('unique_sources', 'N/A')),
            ('Unique countries', stats.get('unique_countries', 'N/A')),
            ('Total citations', stats.get('citation_stats', {}).get('total_citations', 'N/A')),
            ('Mean citations per paper', stats.get('citation_stats', {}).get('mean_citations', 'N/A')),
        ]

        df = pd.DataFrame(data, columns=['Metric', 'Value'])

        return self.df_to_latex(
            df,
            caption="Corpus Overview",
            label="tab:corpus_overview",
            column_format="lr"
        )

    def generate_all_tables(self, results: Dict) -> Dict[str, str]:
        """Generate all tables from results."""
        tables = {}

        # Corpus overview
        if 'descriptive_stats' in results.get('bibliometrics', {}):
            tables['corpus_overview'] = self.format_corpus_overview_table(
                results['bibliometrics']['descriptive_stats']
            )

        # Top journals
        if 'bradford_analysis' in results.get('bibliometrics', {}):
            tables['top_journals'] = self.format_top_journals_table(
                results['bibliometrics']['bradford_analysis']
            )

        # Top authors
        if 'lotka_analysis' in results.get('bibliometrics', {}):
            tables['top_authors'] = self.format_top_authors_table(
                results['bibliometrics']['lotka_analysis']
            )

        # Most cited
        if 'citation_analysis' in results.get('bibliometrics', {}):
            tables['most_cited'] = self.format_most_cited_table(
                results['bibliometrics']['citation_analysis']
            )

        # Countries
        if 'geographic_analysis' in results.get('bibliometrics', {}):
            tables['countries'] = self.format_country_table(
                results['bibliometrics']['geographic_analysis']
            )

        # Topics
        if 'lda' in results.get('topics', {}):
            tables['topics'] = self.format_topic_table(
                results['topics']['lda']
            )

        # Emerging keywords
        if 'keyword_trends' in results.get('temporal', {}):
            tables['emerging'] = self.format_emerging_keywords_table(
                results['temporal']['keyword_trends']
            )

        return tables
