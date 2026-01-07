"""
Temporal Analysis Module

Implements burst detection, strategic diagrams, and thematic evolution analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from itertools import chain

import networkx as nx


class TemporalAnalyzer:
    """Analyzer for temporal patterns in bibliometric data."""

    def __init__(self, df: pd.DataFrame, config: Optional[Dict] = None):
        """
        Initialize temporal analyzer.

        Args:
            df: DataFrame with temporal and keyword data
            config: Configuration dictionary
        """
        self.df = df
        self.config = config or {}
        self.results = {}

    def run_all_analyses(self) -> Dict:
        """Run all temporal analyses."""
        if 'pub_year' not in self.df.columns:
            return {'error': 'No pub_year column'}

        print("Running temporal analysis...")

        # Burst detection
        print("Detecting keyword bursts...")
        self.results['bursts'] = self.detect_bursts()

        # Strategic diagram
        print("Creating strategic diagram data...")
        self.results['strategic_diagram'] = self.create_strategic_diagram()

        # Thematic evolution
        print("Analyzing thematic evolution...")
        self.results['thematic_evolution'] = self.analyze_thematic_evolution()

        # Emerging vs declining keywords
        print("Identifying emerging and declining keywords...")
        self.results['keyword_trends'] = self.analyze_keyword_trends()

        return self.results

    def detect_bursts(self) -> Dict:
        """
        Detect keyword bursts using a simplified Kleinberg-style algorithm.

        A burst is detected when a keyword's frequency in a time window
        significantly exceeds its expected frequency based on overall rate.
        """
        # Get keywords by year
        if 'keywords_all' not in self.df.columns:
            kw_field = 'keywords_author_list' if 'keywords_author_list' in self.df.columns else None
            if not kw_field:
                return {'error': 'No keyword column'}
        else:
            kw_field = 'keywords_all'

        df = self.df[self.df['pub_year'].notna()].copy()

        # Count keywords per year
        keyword_by_year = defaultdict(lambda: defaultdict(int))
        total_by_year = defaultdict(int)

        for _, row in df.iterrows():
            year = int(row['pub_year'])
            keywords = row.get(kw_field, [])
            if keywords:
                for kw in keywords:
                    keyword_by_year[kw][year] += 1
                    total_by_year[year] += 1

        # Calculate overall keyword frequency
        keyword_total = Counter()
        for kw, year_counts in keyword_by_year.items():
            keyword_total[kw] = sum(year_counts.values())

        # Filter to keywords with sufficient frequency
        min_freq = self.config.get('min_keyword_freq', 5)
        valid_keywords = {k for k, c in keyword_total.items() if c >= min_freq}

        # Detect bursts
        years = sorted(total_by_year.keys())
        bursts = []

        for kw in valid_keywords:
            kw_counts = keyword_by_year[kw]
            kw_total = keyword_total[kw]

            # Calculate expected frequency per year
            expected_rate = kw_total / len(years)

            # Find burst periods (years with significantly higher frequency)
            burst_years = []
            burst_strength = []

            for year in years:
                observed = kw_counts.get(year, 0)
                year_total = total_by_year.get(year, 1)

                # Relative frequency compared to expected
                if expected_rate > 0:
                    ratio = observed / expected_rate
                    if ratio > 2.0:  # Burst threshold
                        burst_years.append(year)
                        burst_strength.append(ratio)

            if burst_years:
                # Find continuous burst periods
                burst_periods = self._find_continuous_periods(burst_years)

                for period in burst_periods:
                    period_strength = np.mean([
                        burst_strength[burst_years.index(y)]
                        for y in period if y in burst_years
                    ])

                    bursts.append({
                        'keyword': kw,
                        'start_year': min(period),
                        'end_year': max(period),
                        'duration': len(period),
                        'strength': round(period_strength, 2),
                        'total_freq': kw_total
                    })

        # Sort by strength and recency
        bursts.sort(key=lambda x: (x['end_year'], x['strength']), reverse=True)

        # Identify current bursts (ending in recent years)
        max_year = max(years) if years else 2025
        current_bursts = [b for b in bursts if b['end_year'] >= max_year - 2]
        historical_bursts = [b for b in bursts if b['end_year'] < max_year - 2]

        return {
            'current_bursts': current_bursts[:30],
            'historical_bursts': historical_bursts[:30],
            'total_bursts_detected': len(bursts),
            'year_range': {'min': min(years) if years else None, 'max': max(years) if years else None}
        }

    def _find_continuous_periods(self, years: List[int]) -> List[List[int]]:
        """Find continuous year periods."""
        if not years:
            return []

        years = sorted(years)
        periods = []
        current_period = [years[0]]

        for i in range(1, len(years)):
            if years[i] - years[i-1] <= 2:  # Allow 1-year gap
                current_period.append(years[i])
            else:
                if len(current_period) >= 1:
                    periods.append(current_period)
                current_period = [years[i]]

        if current_period:
            periods.append(current_period)

        return periods

    def create_strategic_diagram(self) -> Dict:
        """
        Create strategic diagram data (centrality vs density analysis).

        Quadrants:
        - Q1 (high centrality, high density): Motor themes
        - Q2 (low centrality, high density): Niche themes
        - Q3 (low centrality, low density): Emerging/declining themes
        - Q4 (high centrality, low density): Basic themes
        """
        # Need keyword co-occurrence network
        if 'keywords_all' not in self.df.columns:
            kw_field = 'keywords_author_list' if 'keywords_author_list' in self.df.columns else None
            if not kw_field:
                return {'error': 'No keyword column'}
        else:
            kw_field = 'keywords_all'

        # Build keyword co-occurrence network
        G = nx.Graph()
        keyword_freq = Counter()
        cooccurrence = Counter()

        for _, row in self.df.iterrows():
            keywords = row.get(kw_field, [])
            if keywords and len(keywords) >= 2:
                keywords = [k.lower() for k in keywords]
                for kw in keywords:
                    keyword_freq[kw] += 1

                from itertools import combinations
                for k1, k2 in combinations(set(keywords), 2):
                    edge = tuple(sorted([k1, k2]))
                    cooccurrence[edge] += 1

        # Filter keywords
        min_freq = self.config.get('min_keyword_freq', 5)
        valid_keywords = {k for k, c in keyword_freq.items() if c >= min_freq}

        # Build network
        for kw in valid_keywords:
            G.add_node(kw, frequency=keyword_freq[kw])

        for (k1, k2), weight in cooccurrence.items():
            if k1 in valid_keywords and k2 in valid_keywords and weight >= 2:
                G.add_edge(k1, k2, weight=weight)

        if G.number_of_nodes() < 5:
            return {'error': 'Too few keywords for strategic diagram'}

        # Detect communities
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(G)
        except ImportError:
            # Fallback: use connected components
            partition = {}
            for i, component in enumerate(nx.connected_components(G)):
                for node in component:
                    partition[node] = i

        # Calculate centrality and density for each cluster
        clusters = defaultdict(list)
        for node, cluster_id in partition.items():
            clusters[cluster_id].append(node)

        cluster_metrics = []
        degree_cent = nx.degree_centrality(G)

        for cluster_id, members in clusters.items():
            if len(members) < 2:
                continue

            # Centrality: average degree centrality of cluster members (external links)
            centrality = np.mean([degree_cent.get(m, 0) for m in members])

            # Density: internal cohesion of cluster
            subgraph = G.subgraph(members)
            if subgraph.number_of_nodes() > 1:
                density = nx.density(subgraph)
            else:
                density = 0

            # Get top keywords in cluster
            top_keywords = sorted(
                members,
                key=lambda x: keyword_freq.get(x, 0),
                reverse=True
            )[:5]

            # Cluster label from top keywords
            label = ' / '.join(top_keywords[:2]).title()

            cluster_metrics.append({
                'cluster_id': cluster_id,
                'label': label,
                'centrality': round(centrality, 4),
                'density': round(density, 4),
                'size': len(members),
                'top_keywords': top_keywords,
                'total_frequency': sum(keyword_freq.get(m, 0) for m in members)
            })

        # Calculate median values for quadrant assignment
        if cluster_metrics:
            median_centrality = np.median([c['centrality'] for c in cluster_metrics])
            median_density = np.median([c['density'] for c in cluster_metrics])

            for cluster in cluster_metrics:
                high_cent = cluster['centrality'] >= median_centrality
                high_dens = cluster['density'] >= median_density

                if high_cent and high_dens:
                    cluster['quadrant'] = 'motor'
                elif not high_cent and high_dens:
                    cluster['quadrant'] = 'niche'
                elif not high_cent and not high_dens:
                    cluster['quadrant'] = 'emerging_declining'
                else:
                    cluster['quadrant'] = 'basic'

        return {
            'clusters': cluster_metrics,
            'median_centrality': round(median_centrality, 4) if cluster_metrics else None,
            'median_density': round(median_density, 4) if cluster_metrics else None,
            'quadrant_summary': {
                'motor': [c for c in cluster_metrics if c.get('quadrant') == 'motor'],
                'niche': [c for c in cluster_metrics if c.get('quadrant') == 'niche'],
                'emerging_declining': [c for c in cluster_metrics if c.get('quadrant') == 'emerging_declining'],
                'basic': [c for c in cluster_metrics if c.get('quadrant') == 'basic']
            }
        }

    def analyze_thematic_evolution(self) -> Dict:
        """Analyze how themes evolve across time periods."""
        if 'time_period' not in self.df.columns:
            return {'error': 'No time_period column'}

        if 'keywords_all' not in self.df.columns:
            kw_field = 'keywords_author_list' if 'keywords_author_list' in self.df.columns else None
            if not kw_field:
                return {'error': 'No keyword column'}
        else:
            kw_field = 'keywords_all'

        # Count keywords per period
        period_keywords = defaultdict(Counter)

        for _, row in self.df.iterrows():
            period = row.get('time_period')
            keywords = row.get(kw_field, [])

            if period and keywords:
                for kw in keywords:
                    period_keywords[period][kw.lower()] += 1

        # Get top keywords per period
        periods = ['early', 'middle', 'recent']
        top_per_period = {}

        for period in periods:
            if period in period_keywords:
                top_kw = period_keywords[period].most_common(30)
                top_per_period[period] = [
                    {'keyword': k, 'count': c}
                    for k, c in top_kw
                ]

        # Track keyword flows between periods
        flows = []
        all_keywords = set()
        for counts in period_keywords.values():
            all_keywords.update(counts.keys())

        # Filter to significant keywords
        min_total = 3
        significant_keywords = {
            kw for kw in all_keywords
            if sum(period_keywords[p].get(kw, 0) for p in periods) >= min_total
        }

        for kw in significant_keywords:
            counts = {p: period_keywords[p].get(kw, 0) for p in periods}
            if any(counts.values()):
                flows.append({
                    'keyword': kw,
                    'early': counts.get('early', 0),
                    'middle': counts.get('middle', 0),
                    'recent': counts.get('recent', 0)
                })

        # Sort by total
        flows.sort(key=lambda x: x['early'] + x['middle'] + x['recent'], reverse=True)

        # Identify new keywords (appearing in recent but not early)
        new_keywords = []
        for kw in significant_keywords:
            early = period_keywords['early'].get(kw, 0)
            recent = period_keywords['recent'].get(kw, 0)
            if early == 0 and recent >= 3:
                new_keywords.append({'keyword': kw, 'recent_count': recent})

        new_keywords.sort(key=lambda x: x['recent_count'], reverse=True)

        # Identify declining keywords
        declining_keywords = []
        for kw in significant_keywords:
            early = period_keywords['early'].get(kw, 0)
            recent = period_keywords['recent'].get(kw, 0)
            if early >= 3 and recent <= early * 0.3:
                declining_keywords.append({
                    'keyword': kw,
                    'early_count': early,
                    'recent_count': recent
                })

        declining_keywords.sort(key=lambda x: x['early_count'], reverse=True)

        return {
            'top_keywords_by_period': top_per_period,
            'keyword_flows': flows[:50],
            'new_keywords': new_keywords[:20],
            'declining_keywords': declining_keywords[:20],
            'period_sizes': {
                p: len(self.df[self.df['time_period'] == p])
                for p in periods
            }
        }

    def analyze_keyword_trends(self) -> Dict:
        """Analyze keyword trends using year-over-year changes."""
        if 'keywords_all' not in self.df.columns:
            kw_field = 'keywords_author_list' if 'keywords_author_list' in self.df.columns else None
            if not kw_field:
                return {'error': 'No keyword column'}
        else:
            kw_field = 'keywords_all'

        df = self.df[self.df['pub_year'].notna()].copy()

        # Count keywords per year
        keyword_by_year = defaultdict(Counter)

        for _, row in df.iterrows():
            year = int(row['pub_year'])
            keywords = row.get(kw_field, [])
            if keywords:
                for kw in keywords:
                    keyword_by_year[year][kw.lower()] += 1

        years = sorted(keyword_by_year.keys())
        if len(years) < 3:
            return {'error': 'Not enough years for trend analysis'}

        # Calculate trends
        # Compare first third vs last third of years
        n_years = len(years)
        early_years = years[:n_years//3]
        recent_years = years[-n_years//3:]

        keyword_trends = []
        all_keywords = set()
        for year_counts in keyword_by_year.values():
            all_keywords.update(year_counts.keys())

        for kw in all_keywords:
            early_count = sum(keyword_by_year[y].get(kw, 0) for y in early_years)
            recent_count = sum(keyword_by_year[y].get(kw, 0) for y in recent_years)
            total = early_count + recent_count

            if total >= 5:  # Minimum threshold
                if early_count > 0:
                    growth = (recent_count - early_count) / early_count * 100
                else:
                    growth = 100 if recent_count > 0 else 0

                keyword_trends.append({
                    'keyword': kw,
                    'early_count': early_count,
                    'recent_count': recent_count,
                    'total': total,
                    'growth_percent': round(growth, 1)
                })

        # Sort by growth
        emerging = sorted(
            [k for k in keyword_trends if k['growth_percent'] > 50],
            key=lambda x: x['growth_percent'],
            reverse=True
        )

        declining = sorted(
            [k for k in keyword_trends if k['growth_percent'] < -30],
            key=lambda x: x['growth_percent']
        )

        stable = sorted(
            [k for k in keyword_trends if -30 <= k['growth_percent'] <= 50],
            key=lambda x: x['total'],
            reverse=True
        )

        return {
            'emerging_keywords': emerging[:30],
            'declining_keywords': declining[:30],
            'stable_keywords': stable[:30],
            'analysis_periods': {
                'early': f"{min(early_years)}-{max(early_years)}",
                'recent': f"{min(recent_years)}-{max(recent_years)}"
            }
        }


def run_temporal_analysis(df: pd.DataFrame, config: Optional[Dict] = None) -> Dict:
    """
    Convenience function to run temporal analysis.

    Args:
        df: DataFrame with temporal data
        config: Configuration dictionary

    Returns:
        Dictionary with temporal analysis results
    """
    analyzer = TemporalAnalyzer(df, config)
    return analyzer.run_all_analyses()
