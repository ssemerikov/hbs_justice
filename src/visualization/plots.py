"""
Static Visualization Module

Creates publication-ready figures using Matplotlib and Seaborn.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Configure matplotlib for publication quality
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

# Color palette
COLORS = sns.color_palette("husl", 10)


class PlotGenerator:
    """Generator for bibliometric visualizations."""

    def __init__(self, output_dir: str, config: Optional[Dict] = None):
        """
        Initialize plot generator.

        Args:
            output_dir: Directory to save figures
            config: Configuration dictionary
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}
        self.dpi = self.config.get('figure_dpi', 300)
        self.format = self.config.get('figure_format', 'png')

    def _save_figure(self, fig: plt.Figure, filename: str):
        """Save figure to output directory."""
        filepath = self.output_dir / f"{filename}.{self.format}"
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"Saved: {filepath}")
        return filepath

    def plot_publication_trends(self, trends_data: Dict) -> str:
        """Create publication trends figure."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Annual publications
        ax1 = axes[0]
        years = list(trends_data['annual_counts'].keys())
        counts = list(trends_data['annual_counts'].values())

        ax1.bar(years, counts, color=COLORS[0], alpha=0.7, edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Publication Year')
        ax1.set_ylabel('Number of Publications')
        ax1.set_title('Annual Publication Output')

        # Add trend line
        z = np.polyfit(years, counts, 2)
        p = np.poly1d(z)
        ax1.plot(years, p(years), '--', color=COLORS[1], linewidth=2, label='Trend')
        ax1.legend()

        # Rotate x-axis labels
        ax1.set_xticks(years[::2])  # Every other year
        ax1.tick_params(axis='x', rotation=45)

        # Cumulative growth
        ax2 = axes[1]
        cumulative = list(trends_data['cumulative_counts'].values())

        ax2.plot(years, cumulative, 'o-', color=COLORS[2], markersize=4, linewidth=2)
        ax2.fill_between(years, cumulative, alpha=0.3, color=COLORS[2])
        ax2.set_xlabel('Publication Year')
        ax2.set_ylabel('Cumulative Publications')
        ax2.set_title('Cumulative Growth')
        ax2.set_xticks(years[::2])
        ax2.tick_params(axis='x', rotation=45)

        # Add doubling time annotation if available
        if trends_data.get('doubling_time_years'):
            dt = trends_data['doubling_time_years']
            ax2.annotate(f'Doubling time: {dt:.1f} years',
                        xy=(0.05, 0.95), xycoords='axes fraction',
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        return self._save_figure(fig, 'fig2_publication_trends')

    def plot_top_journals(self, bradford_data: Dict, n: int = 20) -> str:
        """Create horizontal bar chart of top journals."""
        core_journals = bradford_data.get('core_journals', [])[:n]

        if not core_journals:
            return None

        fig, ax = plt.subplots(figsize=(10, 8))

        journals = [j['journal'][:40] + '...' if len(j['journal']) > 40 else j['journal']
                   for j in core_journals]
        articles = [j['articles'] for j in core_journals]

        y_pos = range(len(journals))
        bars = ax.barh(y_pos, articles, color=COLORS[0], alpha=0.8, edgecolor='black', linewidth=0.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(journals)
        ax.invert_yaxis()
        ax.set_xlabel('Number of Articles')
        ax.set_title(f'Top {n} Journals by Publication Count')

        # Add value labels
        for bar, count in zip(bars, articles):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                   str(count), va='center', fontsize=8)

        plt.tight_layout()
        return self._save_figure(fig, 'fig_top_journals')

    def plot_top_authors(self, lotka_data: Dict, n: int = 20) -> str:
        """Create horizontal bar chart of top authors."""
        top_authors = lotka_data.get('top_authors', [])[:n]

        if not top_authors:
            return None

        fig, ax = plt.subplots(figsize=(10, 8))

        authors = [a['author'][:35] + '...' if len(a['author']) > 35 else a['author']
                  for a in top_authors]
        pubs = [a['publications'] for a in top_authors]

        y_pos = range(len(authors))
        bars = ax.barh(y_pos, pubs, color=COLORS[3], alpha=0.8, edgecolor='black', linewidth=0.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(authors)
        ax.invert_yaxis()
        ax.set_xlabel('Number of Publications')
        ax.set_title(f'Top {n} Authors by Publication Count')

        # Add value labels
        for bar, count in zip(bars, pubs):
            ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                   str(count), va='center', fontsize=8)

        plt.tight_layout()
        return self._save_figure(fig, 'fig_top_authors')

    def plot_country_distribution(self, geo_data: Dict, n: int = 20) -> str:
        """Create bar chart of country distribution."""
        country_dist = geo_data.get('country_distribution', {})

        if not country_dist:
            return None

        countries = list(country_dist.keys())[:n]
        counts = list(country_dist.values())[:n]

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(range(len(countries)), counts, color=COLORS[4], alpha=0.8,
                     edgecolor='black', linewidth=0.5)

        ax.set_xticks(range(len(countries)))
        ax.set_xticklabels(countries, rotation=45, ha='right')
        ax.set_xlabel('Country')
        ax.set_ylabel('Number of Publications')
        ax.set_title(f'Top {n} Countries by Publication Count')

        # Add value labels
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   str(count), ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        return self._save_figure(fig, 'fig_country_distribution')

    def plot_topic_distribution(self, topic_data: Dict) -> str:
        """Create topic distribution visualization."""
        topics = topic_data.get('topics', [])

        if not topics:
            return None

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Topic prevalence bar chart
        ax1 = axes[0]
        topic_ids = [f"Topic {t['topic_id']}" for t in topics]
        prevalence = [topic_data['topic_prevalence'].get(t['topic_id'], 0) for t in topics]

        bars = ax1.barh(range(len(topics)), prevalence, color=COLORS, alpha=0.8)
        ax1.set_yticks(range(len(topics)))
        ax1.set_yticklabels([' / '.join(t['top_words'][:3]) for t in topics])
        ax1.set_xlabel('Topic Prevalence (%)')
        ax1.set_title('Topic Distribution')
        ax1.invert_yaxis()

        # Topic word cloud style visualization
        ax2 = axes[1]
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)

        n_topics = len(topics)
        for i, topic in enumerate(topics[:10]):  # Limit to 10 topics
            y = 0.9 - (i * 0.085)
            words = topic['top_words'][:5]
            text = f"T{topic['topic_id']}: {', '.join(words)}"
            ax2.text(0.02, y, text, fontsize=9, verticalalignment='top',
                    color=COLORS[i % len(COLORS)])

        ax2.set_title('Topic Keywords')
        ax2.axis('off')

        plt.tight_layout()
        return self._save_figure(fig, 'fig7_topics')

    def plot_strategic_diagram(self, strategic_data: Dict) -> str:
        """Create strategic diagram (centrality vs density)."""
        clusters = strategic_data.get('clusters', [])

        if not clusters:
            return None

        fig, ax = plt.subplots(figsize=(10, 8))

        # Get data
        centralities = [c['centrality'] for c in clusters]
        densities = [c['density'] for c in clusters]
        sizes = [c['size'] * 50 for c in clusters]  # Scale for visibility
        labels = [c['label'] for c in clusters]

        # Median lines
        med_cent = strategic_data.get('median_centrality', np.median(centralities))
        med_dens = strategic_data.get('median_density', np.median(densities))

        ax.axvline(med_cent, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(med_dens, color='gray', linestyle='--', alpha=0.5)

        # Color by quadrant
        quadrant_colors = {
            'motor': COLORS[0],
            'niche': COLORS[2],
            'emerging_declining': COLORS[4],
            'basic': COLORS[6]
        }

        colors = [quadrant_colors.get(c.get('quadrant', 'basic'), 'gray') for c in clusters]

        # Scatter plot
        scatter = ax.scatter(centralities, densities, s=sizes, c=colors, alpha=0.7,
                           edgecolors='black', linewidth=0.5)

        # Add labels
        for i, (x, y, label) in enumerate(zip(centralities, densities, labels)):
            ax.annotate(label[:20], (x, y), xytext=(5, 5), textcoords='offset points',
                       fontsize=8, alpha=0.8)

        # Quadrant labels
        ax.text(0.95, 0.95, 'Motor Themes', transform=ax.transAxes, ha='right',
               fontsize=10, color=quadrant_colors['motor'], fontweight='bold')
        ax.text(0.05, 0.95, 'Niche Themes', transform=ax.transAxes, ha='left',
               fontsize=10, color=quadrant_colors['niche'], fontweight='bold')
        ax.text(0.05, 0.05, 'Emerging/Declining', transform=ax.transAxes, ha='left',
               fontsize=10, color=quadrant_colors['emerging_declining'], fontweight='bold')
        ax.text(0.95, 0.05, 'Basic Themes', transform=ax.transAxes, ha='right',
               fontsize=10, color=quadrant_colors['basic'], fontweight='bold')

        ax.set_xlabel('Centrality (External Links)')
        ax.set_ylabel('Density (Internal Cohesion)')
        ax.set_title('Strategic Diagram: Thematic Structure')

        plt.tight_layout()
        return self._save_figure(fig, 'fig6_strategic_diagram')

    def plot_keyword_bursts(self, burst_data: Dict) -> str:
        """Create keyword burst timeline."""
        current_bursts = burst_data.get('current_bursts', [])[:15]

        if not current_bursts:
            return None

        fig, ax = plt.subplots(figsize=(12, 8))

        for i, burst in enumerate(current_bursts):
            start = burst['start_year']
            end = burst['end_year']
            strength = burst['strength']

            ax.barh(i, end - start + 1, left=start, height=0.6,
                   color=COLORS[i % len(COLORS)], alpha=0.7,
                   edgecolor='black', linewidth=0.5)
            ax.text(start - 0.5, i, burst['keyword'][:25], ha='right', va='center', fontsize=9)

        ax.set_yticks([])
        ax.set_xlabel('Year')
        ax.set_title('Keyword Burst Detection (Recent Active Bursts)')

        # Set x-axis range
        year_range = burst_data.get('year_range', {})
        if year_range.get('min') and year_range.get('max'):
            ax.set_xlim(year_range['min'] - 1, year_range['max'] + 1)

        plt.tight_layout()
        return self._save_figure(fig, 'fig10_bursts')

    def plot_thematic_evolution(self, evolution_data: Dict) -> str:
        """Create thematic evolution visualization."""
        flows = evolution_data.get('keyword_flows', [])[:20]

        if not flows:
            return None

        fig, ax = plt.subplots(figsize=(12, 8))

        keywords = [f['keyword'][:20] for f in flows]
        early = [f['early'] for f in flows]
        middle = [f['middle'] for f in flows]
        recent = [f['recent'] for f in flows]

        x = np.arange(len(keywords))
        width = 0.25

        ax.barh(x - width, early, width, label='Early', color=COLORS[0], alpha=0.8)
        ax.barh(x, middle, width, label='Middle', color=COLORS[2], alpha=0.8)
        ax.barh(x + width, recent, width, label='Recent', color=COLORS[4], alpha=0.8)

        ax.set_yticks(x)
        ax.set_yticklabels(keywords)
        ax.invert_yaxis()
        ax.set_xlabel('Frequency')
        ax.set_title('Keyword Evolution Across Time Periods')
        ax.legend()

        plt.tight_layout()
        return self._save_figure(fig, 'fig_thematic_evolution')

    def plot_citation_distribution(self, citation_data: Dict) -> str:
        """Create citation distribution visualization."""
        classes = citation_data.get('citation_classes', {})

        if not classes:
            return None

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Pie chart
        ax1 = axes[0]
        labels = list(classes.keys())
        sizes = list(classes.values())

        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=COLORS[:len(labels)],
               startangle=90)
        ax1.set_title('Citation Distribution')

        # Bar chart
        ax2 = axes[1]
        ax2.bar(range(len(labels)), sizes, color=COLORS[:len(labels)], alpha=0.8,
               edgecolor='black', linewidth=0.5)
        ax2.set_xticks(range(len(labels)))
        ax2.set_xticklabels(labels, rotation=45, ha='right')
        ax2.set_ylabel('Number of Papers')
        ax2.set_title('Papers by Citation Class')

        plt.tight_layout()
        return self._save_figure(fig, 'fig_citation_distribution')

    def plot_prisma_diagram(self, stats: Dict) -> str:
        """Create PRISMA flow diagram."""
        fig, ax = plt.subplots(figsize=(10, 12))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        ax.axis('off')

        # Box style
        bbox_props = dict(boxstyle="round,pad=0.3", facecolor="lightblue",
                         edgecolor="black", linewidth=1.5)

        # Identification
        ax.text(5, 11, "IDENTIFICATION", ha='center', fontsize=12, fontweight='bold')
        ax.text(5, 10.3, f"Records identified through\nWeb of Science\n(n = {stats.get('total_records', 'N/A')})",
               ha='center', fontsize=10, bbox=bbox_props)

        # Arrow
        ax.annotate('', xy=(5, 9), xytext=(5, 9.5),
                   arrowprops=dict(arrowstyle='->', lw=1.5))

        # Screening
        ax.text(5, 8.5, "SCREENING", ha='center', fontsize=12, fontweight='bold')
        ax.text(5, 7.8, f"Records after duplicate removal\n(n = {stats.get('total_records', 'N/A')})",
               ha='center', fontsize=10, bbox=bbox_props)

        # Arrow
        ax.annotate('', xy=(5, 6.5), xytext=(5, 7),
                   arrowprops=dict(arrowstyle='->', lw=1.5))

        # Eligibility
        ax.text(5, 6, "ELIGIBILITY", ha='center', fontsize=12, fontweight='bold')
        ax.text(5, 5.3, f"Full-text articles assessed\n(n = {stats.get('total_records', 'N/A')})",
               ha='center', fontsize=10, bbox=bbox_props)

        # Arrow
        ax.annotate('', xy=(5, 4), xytext=(5, 4.5),
                   arrowprops=dict(arrowstyle='->', lw=1.5))

        # Included
        ax.text(5, 3.5, "INCLUDED", ha='center', fontsize=12, fontweight='bold')

        bbox_included = dict(boxstyle="round,pad=0.3", facecolor="lightgreen",
                            edgecolor="black", linewidth=1.5)
        ax.text(5, 2.5, f"Studies included in\nbibliometric analysis\n(n = {stats.get('total_records', 'N/A')})",
               ha='center', fontsize=10, bbox=bbox_included)

        # Year range
        year_range = stats.get('date_range', {})
        if year_range:
            ax.text(5, 1, f"Publication years: {year_range.get('min', 'N/A')} - {year_range.get('max', 'N/A')}",
                   ha='center', fontsize=9, style='italic')

        plt.tight_layout()
        return self._save_figure(fig, 'fig1_prisma')

    def generate_all_plots(self, results: Dict) -> List[str]:
        """Generate all plots from analysis results."""
        generated = []

        # PRISMA diagram
        if 'descriptive_stats' in results.get('bibliometrics', {}):
            path = self.plot_prisma_diagram(results['bibliometrics']['descriptive_stats'])
            if path:
                generated.append(path)

        # Publication trends
        if 'publication_trends' in results.get('bibliometrics', {}):
            path = self.plot_publication_trends(results['bibliometrics']['publication_trends'])
            if path:
                generated.append(path)

        # Top journals
        if 'bradford_analysis' in results.get('bibliometrics', {}):
            path = self.plot_top_journals(results['bibliometrics']['bradford_analysis'])
            if path:
                generated.append(path)

        # Top authors
        if 'lotka_analysis' in results.get('bibliometrics', {}):
            path = self.plot_top_authors(results['bibliometrics']['lotka_analysis'])
            if path:
                generated.append(path)

        # Country distribution
        if 'geographic_analysis' in results.get('bibliometrics', {}):
            path = self.plot_country_distribution(results['bibliometrics']['geographic_analysis'])
            if path:
                generated.append(path)

        # Topic distribution
        if 'lda' in results.get('topics', {}):
            path = self.plot_topic_distribution(results['topics']['lda'])
            if path:
                generated.append(path)

        # Strategic diagram
        if 'strategic_diagram' in results.get('temporal', {}):
            path = self.plot_strategic_diagram(results['temporal']['strategic_diagram'])
            if path:
                generated.append(path)

        # Keyword bursts
        if 'bursts' in results.get('temporal', {}):
            path = self.plot_keyword_bursts(results['temporal']['bursts'])
            if path:
                generated.append(path)

        # Thematic evolution
        if 'thematic_evolution' in results.get('temporal', {}):
            path = self.plot_thematic_evolution(results['temporal']['thematic_evolution'])
            if path:
                generated.append(path)

        # Citation distribution
        if 'citation_analysis' in results.get('bibliometrics', {}):
            path = self.plot_citation_distribution(results['bibliometrics']['citation_analysis'])
            if path:
                generated.append(path)

        return generated
