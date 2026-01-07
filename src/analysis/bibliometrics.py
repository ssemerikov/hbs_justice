"""
Bibliometric Analysis Module

Implements Bradford's Law, Lotka's Law, citation analysis, and publication trends.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from typing import Dict, List, Tuple, Optional
from collections import Counter
from itertools import chain


class BibliometricAnalyzer:
    """Analyzer for bibliometric patterns and laws."""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize analyzer with cleaned DataFrame.

        Args:
            df: Cleaned DataFrame from preprocessing
        """
        self.df = df
        self.results = {}

    def run_all_analyses(self) -> Dict:
        """Run all bibliometric analyses."""
        self.results['publication_trends'] = self.analyze_publication_trends()
        self.results['bradford_analysis'] = self.bradford_zones()
        self.results['lotka_analysis'] = self.lotka_analysis()
        self.results['citation_analysis'] = self.citation_analysis()
        self.results['geographic_analysis'] = self.geographic_analysis()
        self.results['descriptive_stats'] = self.descriptive_statistics()
        return self.results

    def descriptive_statistics(self) -> Dict:
        """Calculate descriptive statistics for the corpus."""
        df = self.df

        stats_dict = {
            'total_records': len(df),
            'date_range': {
                'min': int(df['pub_year'].min()) if df['pub_year'].notna().any() else None,
                'max': int(df['pub_year'].max()) if df['pub_year'].notna().any() else None,
            },
        }

        # Document types
        if 'document_type' in df.columns:
            stats_dict['document_types'] = df['document_type'].value_counts().head(10).to_dict()

        # Languages
        if 'language' in df.columns:
            stats_dict['languages'] = df['language'].value_counts().to_dict()

        # Abstract coverage
        if 'has_abstract' in df.columns:
            stats_dict['abstract_coverage'] = {
                'with_abstract': int(df['has_abstract'].sum()),
                'without_abstract': int((~df['has_abstract']).sum()),
                'percentage': round(df['has_abstract'].mean() * 100, 1)
            }

        # Author statistics
        if 'num_authors' in df.columns:
            stats_dict['author_stats'] = {
                'mean_authors_per_paper': round(df['num_authors'].mean(), 2),
                'median_authors_per_paper': int(df['num_authors'].median()),
                'max_authors': int(df['num_authors'].max()),
                'single_author_papers': int((df['num_authors'] == 1).sum()),
                'single_author_percentage': round((df['num_authors'] == 1).mean() * 100, 1)
            }

        # Citation statistics
        if 'times_cited' in df.columns:
            stats_dict['citation_stats'] = {
                'total_citations': int(df['times_cited'].sum()),
                'mean_citations': round(df['times_cited'].mean(), 2),
                'median_citations': int(df['times_cited'].median()),
                'max_citations': int(df['times_cited'].max()),
                'uncited_papers': int((df['times_cited'] == 0).sum()),
                'uncited_percentage': round((df['times_cited'] == 0).mean() * 100, 1)
            }

        # Reference statistics
        if 'num_references' in df.columns:
            stats_dict['reference_stats'] = {
                'mean_references': round(df['num_references'].mean(), 2),
                'median_references': int(df['num_references'].median()),
                'total_references': int(df['num_references'].sum())
            }

        # Unique counts
        if 'authors_list' in df.columns:
            all_authors = list(chain.from_iterable(
                df['authors_list'].dropna().tolist()
            ))
            stats_dict['unique_authors'] = len(set(all_authors))

        if 'source' in df.columns:
            stats_dict['unique_sources'] = df['source'].nunique()

        if 'countries_cleaned' in df.columns:
            all_countries = list(chain.from_iterable(
                df['countries_cleaned'].dropna().tolist()
            ))
            stats_dict['unique_countries'] = len(set(all_countries))

        return stats_dict

    def analyze_publication_trends(self) -> Dict:
        """Analyze publication trends over time."""
        if 'pub_year' not in self.df.columns:
            return {}

        df = self.df[self.df['pub_year'].notna()].copy()

        # Annual publication counts
        annual_counts = df['pub_year'].value_counts().sort_index()
        years = annual_counts.index.tolist()
        counts = annual_counts.values.tolist()

        # Cumulative growth
        cumulative = np.cumsum(counts)

        # Growth rate calculation
        growth_rates = []
        for i in range(1, len(counts)):
            if counts[i-1] > 0:
                rate = (counts[i] - counts[i-1]) / counts[i-1] * 100
                growth_rates.append(rate)
            else:
                growth_rates.append(0)

        # Fit exponential growth model: y = a * exp(b * x)
        exp_fit = self._fit_exponential_growth(years, counts)

        # Fit logistic growth model: y = L / (1 + exp(-k*(x-x0)))
        logistic_fit = self._fit_logistic_growth(years, cumulative)

        # Calculate doubling time from exponential fit
        doubling_time = None
        if exp_fit and exp_fit.get('growth_rate'):
            r = exp_fit['growth_rate']
            if r > 0:
                doubling_time = np.log(2) / r

        # Period analysis
        period_stats = {}
        if 'time_period' in df.columns:
            for period in ['early', 'middle', 'recent']:
                period_df = df[df['time_period'] == period]
                if len(period_df) > 0:
                    period_stats[period] = {
                        'count': len(period_df),
                        'year_range': f"{int(period_df['pub_year'].min())}-{int(period_df['pub_year'].max())}",
                        'mean_citations': round(period_df['times_cited'].mean(), 2) if 'times_cited' in period_df.columns else None
                    }

        return {
            'annual_counts': dict(zip([int(y) for y in years], [int(c) for c in counts])),
            'cumulative_counts': dict(zip([int(y) for y in years], [int(c) for c in cumulative])),
            'growth_rates': dict(zip([int(y) for y in years[1:]], [round(r, 2) for r in growth_rates])),
            'mean_growth_rate': round(np.mean(growth_rates), 2) if growth_rates else None,
            'exponential_fit': exp_fit,
            'logistic_fit': logistic_fit,
            'doubling_time_years': round(doubling_time, 2) if doubling_time else None,
            'period_statistics': period_stats
        }

    def _fit_exponential_growth(self, years: List, counts: List) -> Optional[Dict]:
        """Fit exponential growth model."""
        try:
            x = np.array(years) - min(years)  # Normalize to start at 0
            y = np.array(counts)

            def exp_func(x, a, b):
                return a * np.exp(b * x)

            # Initial guess
            popt, pcov = curve_fit(exp_func, x, y, p0=[1, 0.1], maxfev=5000)

            # Calculate R-squared
            y_pred = exp_func(x, *popt)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            return {
                'initial_value': round(popt[0], 4),
                'growth_rate': round(popt[1], 4),
                'r_squared': round(r_squared, 4)
            }
        except Exception:
            return None

    def _fit_logistic_growth(self, years: List, cumulative: List) -> Optional[Dict]:
        """Fit logistic growth model."""
        try:
            x = np.array(years) - min(years)
            y = np.array(cumulative)

            def logistic_func(x, L, k, x0):
                return L / (1 + np.exp(-k * (x - x0)))

            # Initial guesses
            L_init = max(y) * 1.5
            k_init = 0.1
            x0_init = len(x) / 2

            popt, pcov = curve_fit(
                logistic_func, x, y,
                p0=[L_init, k_init, x0_init],
                maxfev=5000,
                bounds=([0, 0, 0], [np.inf, np.inf, np.inf])
            )

            # Calculate R-squared
            y_pred = logistic_func(x, *popt)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            return {
                'carrying_capacity': round(popt[0], 0),
                'growth_rate': round(popt[1], 4),
                'midpoint_year': int(min(years) + popt[2]),
                'r_squared': round(r_squared, 4)
            }
        except Exception:
            return None

    def bradford_zones(self, n_zones: int = 3) -> Dict:
        """
        Perform Bradford's Law analysis for journal distribution.

        Bradford's Law states that journals can be divided into zones
        with roughly equal number of articles, where the number of
        journals in each zone follows a geometric progression.
        """
        if 'source' not in self.df.columns:
            return {}

        # Count articles per journal
        journal_counts = self.df['source'].value_counts()

        total_articles = journal_counts.sum()
        total_journals = len(journal_counts)
        articles_per_zone = total_articles / n_zones

        zones = []
        current_zone = 1
        zone_articles = 0
        zone_journals = []

        for journal, count in journal_counts.items():
            zone_journals.append({'journal': journal, 'articles': count})
            zone_articles += count

            if zone_articles >= articles_per_zone and current_zone < n_zones:
                zones.append({
                    'zone': current_zone,
                    'journals': zone_journals.copy(),
                    'journal_count': len(zone_journals),
                    'article_count': zone_articles
                })
                zone_journals = []
                zone_articles = 0
                current_zone += 1

        # Add last zone
        if zone_journals:
            zones.append({
                'zone': current_zone,
                'journals': zone_journals,
                'journal_count': len(zone_journals),
                'article_count': zone_articles
            })

        # Calculate Bradford multiplier
        multipliers = []
        for i in range(1, len(zones)):
            if zones[i-1]['journal_count'] > 0:
                multiplier = zones[i]['journal_count'] / zones[i-1]['journal_count']
                multipliers.append(multiplier)

        # Core journals (Zone 1)
        core_journals = zones[0]['journals'] if zones else []

        return {
            'zones': [{
                'zone': z['zone'],
                'journal_count': z['journal_count'],
                'article_count': z['article_count'],
                'top_journals': z['journals'][:10]  # Top 10 per zone
            } for z in zones],
            'bradford_multiplier': round(np.mean(multipliers), 2) if multipliers else None,
            'core_journals': core_journals[:20],  # Top 20 core journals
            'total_journals': total_journals,
            'total_articles': total_articles
        }

    def lotka_analysis(self) -> Dict:
        """
        Perform Lotka's Law analysis for author productivity.

        Lotka's Law: y_n = y_1 / n^c
        Where y_n is the number of authors with n publications,
        y_1 is the number of authors with 1 publication,
        and c is typically around 2.
        """
        if 'authors_list' not in self.df.columns:
            return {}

        # Count publications per author
        all_authors = list(chain.from_iterable(
            self.df['authors_list'].dropna().tolist()
        ))
        author_counts = Counter(all_authors)

        # Distribution of productivity
        productivity_dist = Counter(author_counts.values())
        sorted_prod = sorted(productivity_dist.items())

        # Fit Lotka's Law: y = C / x^n
        x = np.array([p[0] for p in sorted_prod])
        y = np.array([p[1] for p in sorted_prod])

        lotka_fit = self._fit_lotka(x, y)

        # Calculate theoretical vs observed
        if lotka_fit:
            y1 = productivity_dist.get(1, 0)
            theoretical = [y1 / (n ** lotka_fit['exponent']) for n in x]
        else:
            theoretical = []

        # Most prolific authors
        top_authors = sorted(author_counts.items(), key=lambda x: x[1], reverse=True)[:50]

        # Calculate h-index for authors with multiple papers
        author_h_indices = self._calculate_author_h_indices()

        return {
            'productivity_distribution': dict(sorted_prod),
            'lotka_fit': lotka_fit,
            'theoretical_vs_observed': {
                'x': x.tolist(),
                'observed': y.tolist(),
                'theoretical': [round(t, 2) for t in theoretical]
            } if theoretical else None,
            'top_authors': [{'author': a, 'publications': c} for a, c in top_authors],
            'total_unique_authors': len(author_counts),
            'single_paper_authors': productivity_dist.get(1, 0),
            'single_paper_percentage': round(productivity_dist.get(1, 0) / len(author_counts) * 100, 1),
            'author_h_indices': author_h_indices[:20]  # Top 20 by h-index
        }

    def _fit_lotka(self, x: np.ndarray, y: np.ndarray) -> Optional[Dict]:
        """Fit Lotka's inverse power law."""
        try:
            # Log-transform for linear regression
            log_x = np.log(x)
            log_y = np.log(y)

            # Linear regression
            slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_y)

            # Lotka's exponent is negative of slope
            exponent = -slope
            constant = np.exp(intercept)

            # Kolmogorov-Smirnov test
            observed_freq = y / y.sum()
            theoretical_freq = (constant / x ** exponent)
            theoretical_freq = theoretical_freq / theoretical_freq.sum()

            ks_stat, ks_pvalue = stats.kstest(observed_freq, theoretical_freq)

            return {
                'exponent': round(exponent, 4),
                'constant': round(constant, 4),
                'r_squared': round(r_value ** 2, 4),
                'p_value': round(p_value, 6),
                'ks_statistic': round(ks_stat, 4),
                'ks_pvalue': round(ks_pvalue, 4),
                'fits_lotka': exponent >= 1.5 and exponent <= 3.5  # Typical range
            }
        except Exception:
            return None

    def _calculate_author_h_indices(self) -> List[Dict]:
        """Calculate h-index for each author."""
        if 'authors_list' not in self.df.columns or 'times_cited' not in self.df.columns:
            return []

        # Get citations per paper for each author
        author_citations = {}
        for _, row in self.df.iterrows():
            authors = row.get('authors_list', [])
            citations = row.get('times_cited', 0)
            if pd.isna(citations):
                citations = 0
            for author in (authors or []):
                if author not in author_citations:
                    author_citations[author] = []
                author_citations[author].append(citations)

        # Calculate h-index for each author
        h_indices = []
        for author, citations in author_citations.items():
            if len(citations) >= 2:  # Need at least 2 papers for meaningful h-index
                h = self._calculate_h_index(citations)
                h_indices.append({
                    'author': author,
                    'h_index': h,
                    'total_papers': len(citations),
                    'total_citations': sum(citations)
                })

        # Sort by h-index
        h_indices.sort(key=lambda x: (x['h_index'], x['total_citations']), reverse=True)
        return h_indices

    def _calculate_h_index(self, citations: List[int]) -> int:
        """Calculate h-index from list of citation counts."""
        citations_sorted = sorted(citations, reverse=True)
        h = 0
        for i, c in enumerate(citations_sorted, 1):
            if c >= i:
                h = i
            else:
                break
        return h

    def citation_analysis(self) -> Dict:
        """Perform citation analysis."""
        if 'times_cited' not in self.df.columns:
            return {}

        df = self.df[self.df['times_cited'].notna()].copy()

        citations = df['times_cited'].values

        # Basic statistics
        stats_dict = {
            'total_citations': int(np.sum(citations)),
            'mean': round(np.mean(citations), 2),
            'median': int(np.median(citations)),
            'std': round(np.std(citations), 2),
            'max': int(np.max(citations)),
            'min': int(np.min(citations)),
        }

        # Citation distribution (percentiles)
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        stats_dict['percentiles'] = {
            p: int(np.percentile(citations, p)) for p in percentiles
        }

        # Citation classes
        citation_classes = {
            'uncited': (citations == 0).sum(),
            '1-5_citations': ((citations >= 1) & (citations <= 5)).sum(),
            '6-10_citations': ((citations >= 6) & (citations <= 10)).sum(),
            '11-50_citations': ((citations >= 11) & (citations <= 50)).sum(),
            '51-100_citations': ((citations >= 51) & (citations <= 100)).sum(),
            'over_100_citations': (citations > 100).sum()
        }
        stats_dict['citation_classes'] = citation_classes

        # Pareto analysis (80/20 rule)
        sorted_citations = np.sort(citations)[::-1]
        cumsum = np.cumsum(sorted_citations)
        total = cumsum[-1]
        papers_for_80pct = np.searchsorted(cumsum, 0.8 * total) + 1
        stats_dict['pareto'] = {
            'papers_for_80pct_citations': int(papers_for_80pct),
            'percentage_of_papers': round(papers_for_80pct / len(citations) * 100, 1)
        }

        # Most cited papers
        top_cited = df.nlargest(25, 'times_cited')[
            ['title', 'authors_full', 'pub_year', 'source', 'times_cited', 'doi']
        ].to_dict('records')

        stats_dict['most_cited_papers'] = top_cited

        # Citation trends over time
        if 'pub_year' in df.columns:
            yearly_citations = df.groupby('pub_year')['times_cited'].agg(['sum', 'mean', 'count'])
            stats_dict['yearly_citation_stats'] = yearly_citations.to_dict()

        return stats_dict

    def geographic_analysis(self) -> Dict:
        """Analyze geographic distribution of research."""
        if 'countries_cleaned' not in self.df.columns:
            return {}

        # Count papers per country
        all_countries = list(chain.from_iterable(
            self.df['countries_cleaned'].dropna().tolist()
        ))
        country_counts = Counter(all_countries)

        # International collaboration statistics
        collab_stats = {}
        if 'international_collab' in self.df.columns:
            collab_stats = {
                'international_papers': int(self.df['international_collab'].sum()),
                'domestic_papers': int((~self.df['international_collab']).sum()),
                'international_percentage': round(self.df['international_collab'].mean() * 100, 1)
            }

        if 'num_countries' in self.df.columns:
            collab_stats['mean_countries_per_paper'] = round(self.df['num_countries'].mean(), 2)

        # Top countries
        top_countries = country_counts.most_common(30)

        # Regional analysis
        regions = self._categorize_regions(country_counts)

        # Citation analysis by country
        country_citations = self._citations_by_country()

        return {
            'country_distribution': dict(top_countries),
            'total_unique_countries': len(country_counts),
            'collaboration_stats': collab_stats,
            'regional_distribution': regions,
            'country_citations': country_citations
        }

    def _categorize_regions(self, country_counts: Counter) -> Dict:
        """Categorize countries into regions."""
        regions = {
            'North America': ['United States', 'Canada', 'Mexico'],
            'Europe': ['United Kingdom', 'Germany', 'France', 'Spain', 'Italy',
                      'Netherlands', 'Belgium', 'Sweden', 'Norway', 'Denmark',
                      'Finland', 'Switzerland', 'Austria', 'Ireland', 'Portugal',
                      'Poland', 'Czech Republic', 'Hungary', 'Greece'],
            'Asia Pacific': ['China', 'Japan', 'South Korea', 'Australia',
                           'New Zealand', 'Singapore', 'Hong Kong', 'Taiwan',
                           'Malaysia', 'Thailand', 'Indonesia', 'India', 'Pakistan'],
            'Latin America': ['Brazil', 'Argentina', 'Chile', 'Colombia', 'Peru'],
            'Middle East & Africa': ['Israel', 'Turkey', 'South Africa', 'Egypt',
                                    'Nigeria', 'Kenya', 'Iran', 'Saudi Arabia', 'UAE']
        }

        region_counts = {}
        for region, countries in regions.items():
            count = sum(country_counts.get(c, 0) for c in countries)
            region_counts[region] = count

        # Other
        categorized = set(chain.from_iterable(regions.values()))
        other_count = sum(c for country, c in country_counts.items()
                        if country not in categorized)
        region_counts['Other'] = other_count

        return region_counts

    def _citations_by_country(self) -> List[Dict]:
        """Calculate citation statistics by country."""
        if 'countries_cleaned' not in self.df.columns or 'times_cited' not in self.df.columns:
            return []

        country_citations = {}
        for _, row in self.df.iterrows():
            countries = row.get('countries_cleaned', [])
            citations = row.get('times_cited', 0)
            if pd.isna(citations):
                citations = 0
            for country in (countries or []):
                if country not in country_citations:
                    country_citations[country] = {'papers': 0, 'citations': 0}
                country_citations[country]['papers'] += 1
                country_citations[country]['citations'] += citations

        # Calculate mean citations and sort
        result = []
        for country, stats in country_citations.items():
            if stats['papers'] >= 5:  # Minimum threshold
                result.append({
                    'country': country,
                    'papers': stats['papers'],
                    'total_citations': stats['citations'],
                    'mean_citations': round(stats['citations'] / stats['papers'], 2)
                })

        result.sort(key=lambda x: x['total_citations'], reverse=True)
        return result[:30]


def run_bibliometric_analysis(df: pd.DataFrame) -> Dict:
    """
    Convenience function to run all bibliometric analyses.

    Args:
        df: Cleaned DataFrame

    Returns:
        Dictionary with all analysis results
    """
    analyzer = BibliometricAnalyzer(df)
    return analyzer.run_all_analyses()
