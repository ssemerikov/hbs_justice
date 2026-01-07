"""
Network Analysis Module

Implements co-authorship, keyword co-occurrence, bibliographic coupling,
and co-citation network analysis with community detection.
"""

import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

try:
    import community as community_louvain
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False


class NetworkAnalyzer:
    """Analyzer for bibliometric networks."""

    def __init__(self, df: pd.DataFrame, config: Optional[Dict] = None):
        """
        Initialize network analyzer.

        Args:
            df: Cleaned DataFrame
            config: Configuration dictionary with thresholds
        """
        self.df = df
        self.config = config or {}
        self.networks = {}
        self.results = {}

    def run_all_analyses(self) -> Dict:
        """Run all network analyses."""
        print("Building co-authorship network...")
        self.networks['coauthorship'] = self.build_coauthorship_network()
        self.results['coauthorship'] = self.analyze_network(
            self.networks['coauthorship'], 'coauthorship'
        )

        print("Building keyword co-occurrence network...")
        self.networks['keywords'] = self.build_keyword_network()
        self.results['keywords'] = self.analyze_network(
            self.networks['keywords'], 'keywords'
        )

        print("Building co-citation network...")
        self.networks['cocitation'] = self.build_cocitation_network()
        self.results['cocitation'] = self.analyze_network(
            self.networks['cocitation'], 'cocitation'
        )

        print("Building bibliographic coupling network...")
        self.networks['coupling'] = self.build_coupling_network()
        self.results['coupling'] = self.analyze_network(
            self.networks['coupling'], 'coupling'
        )

        return self.results

    def build_coauthorship_network(self) -> nx.Graph:
        """Build co-authorship network."""
        G = nx.Graph()

        if 'authors_list' not in self.df.columns:
            return G

        min_collab = self.config.get('min_collaborations', 1)

        # Count collaborations
        edge_weights = Counter()
        author_papers = Counter()

        for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Processing authors"):
            authors = row.get('authors_list', [])
            if not authors or len(authors) < 2:
                continue

            # Count papers per author
            for author in authors:
                author_papers[author] += 1

            # Count co-authorships
            for a1, a2 in combinations(authors, 2):
                edge = tuple(sorted([a1, a2]))
                edge_weights[edge] += 1

        # Add nodes
        for author, papers in author_papers.items():
            G.add_node(author, papers=papers, label=author)

        # Add edges
        for (a1, a2), weight in edge_weights.items():
            if weight >= min_collab:
                G.add_edge(a1, a2, weight=weight)

        # Add country attribute if available
        if 'authors_list' in self.df.columns and 'countries_cleaned' in self.df.columns:
            author_countries = defaultdict(list)
            for _, row in self.df.iterrows():
                authors = row.get('authors_list', [])
                countries = row.get('countries_cleaned', [])
                if authors and countries:
                    for author in authors:
                        author_countries[author].extend(countries)

            for author in G.nodes():
                countries = author_countries.get(author, [])
                if countries:
                    most_common = Counter(countries).most_common(1)
                    G.nodes[author]['country'] = most_common[0][0] if most_common else 'Unknown'

        return G

    def build_keyword_network(self) -> nx.Graph:
        """Build keyword co-occurrence network."""
        G = nx.Graph()

        # Prefer author keywords, fall back to combined
        if 'keywords_author_cleaned' in self.df.columns:
            kw_field = 'keywords_author_cleaned'
        elif 'keywords_all' in self.df.columns:
            kw_field = 'keywords_all'
        elif 'keywords_author_list' in self.df.columns:
            kw_field = 'keywords_author_list'
        else:
            return G

        min_freq = self.config.get('min_keyword_freq', 5)
        min_cooccur = self.config.get('min_cooccurrence', 3)

        # Count keyword frequencies
        keyword_freq = Counter()
        cooccurrence = Counter()

        for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Processing keywords"):
            keywords = row.get(kw_field, [])
            if not keywords:
                continue

            # Normalize keywords
            keywords = [k.lower().strip() for k in keywords if k]
            keywords = list(set(keywords))  # Remove duplicates within paper

            for kw in keywords:
                keyword_freq[kw] += 1

            if len(keywords) >= 2:
                for k1, k2 in combinations(keywords, 2):
                    edge = tuple(sorted([k1, k2]))
                    cooccurrence[edge] += 1

        # Filter by minimum frequency
        valid_keywords = {k for k, c in keyword_freq.items() if c >= min_freq}

        # Add nodes
        for kw in valid_keywords:
            G.add_node(kw, frequency=keyword_freq[kw], label=kw)

        # Add edges
        for (k1, k2), weight in cooccurrence.items():
            if k1 in valid_keywords and k2 in valid_keywords and weight >= min_cooccur:
                G.add_edge(k1, k2, weight=weight)

        return G

    def build_cocitation_network(self) -> nx.Graph:
        """Build co-citation network from cited references."""
        G = nx.Graph()

        if 'cited_refs_parsed' not in self.df.columns and 'cited_refs_list' not in self.df.columns:
            return G

        min_citations = self.config.get('min_cocitation', 3)

        # Parse citations and count co-citations
        citation_freq = Counter()
        cocitation = Counter()

        use_parsed = 'cited_refs_parsed' in self.df.columns

        for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Processing citations"):
            if use_parsed:
                refs = row.get('cited_refs_parsed', [])
                # Create unique identifier for each reference
                ref_ids = []
                for ref in (refs or []):
                    # Use first author + year as identifier
                    author = ref.get('first_author', '')
                    year = ref.get('year', '')
                    if author and year:
                        ref_id = f"{author}, {year}"
                        ref_ids.append(ref_id)
            else:
                refs = row.get('cited_refs_list', [])
                ref_ids = refs[:100] if refs else []  # Limit for performance

            if not ref_ids:
                continue

            ref_ids = list(set(ref_ids))  # Remove duplicates

            for ref_id in ref_ids:
                citation_freq[ref_id] += 1

            if len(ref_ids) >= 2:
                for r1, r2 in combinations(ref_ids[:50], 2):  # Limit combinations
                    edge = tuple(sorted([r1, r2]))
                    cocitation[edge] += 1

        # Filter by minimum citations
        valid_refs = {r for r, c in citation_freq.items() if c >= min_citations}

        # Add nodes (limit to top N for manageability)
        max_nodes = self.config.get('max_cocitation_nodes', 500)
        top_refs = sorted(valid_refs, key=lambda x: citation_freq[x], reverse=True)[:max_nodes]

        for ref in top_refs:
            G.add_node(ref, citations=citation_freq[ref], label=ref)

        # Add edges
        for (r1, r2), weight in cocitation.items():
            if r1 in top_refs and r2 in top_refs and weight >= 2:
                G.add_edge(r1, r2, weight=weight)

        return G

    def build_coupling_network(self) -> nx.Graph:
        """Build bibliographic coupling network (papers sharing references)."""
        G = nx.Graph()

        if 'cited_refs_list' not in self.df.columns:
            return G

        min_shared = self.config.get('min_shared_refs', 5)

        # Get paper-reference relationships
        paper_refs = {}
        for idx, row in self.df.iterrows():
            refs = row.get('cited_refs_list', [])
            if refs:
                paper_id = row.get('wos_id', str(idx))
                title = row.get('title', f'Paper {idx}')[:50]
                paper_refs[paper_id] = {
                    'refs': set(refs),
                    'title': title
                }

        # Calculate coupling (shared references)
        paper_ids = list(paper_refs.keys())

        # Limit for performance
        max_papers = 500
        if len(paper_ids) > max_papers:
            # Select papers with most references
            paper_ids = sorted(
                paper_ids,
                key=lambda x: len(paper_refs[x]['refs']),
                reverse=True
            )[:max_papers]

        # Add nodes
        for pid in paper_ids:
            G.add_node(pid, title=paper_refs[pid]['title'], label=paper_refs[pid]['title'][:30])

        # Calculate coupling strength
        for i, p1 in enumerate(tqdm(paper_ids, desc="Calculating coupling")):
            refs1 = paper_refs[p1]['refs']
            for p2 in paper_ids[i+1:]:
                refs2 = paper_refs[p2]['refs']
                shared = len(refs1 & refs2)
                if shared >= min_shared:
                    G.add_edge(p1, p2, weight=shared)

        return G

    def analyze_network(self, G: nx.Graph, network_name: str) -> Dict:
        """Analyze network structure and metrics."""
        if G.number_of_nodes() == 0:
            return {'error': 'Empty network'}

        results = {
            'basic_stats': self._basic_network_stats(G),
            'centrality': self._centrality_measures(G),
            'communities': self._detect_communities(G),
            'network_name': network_name
        }

        # Additional metrics for larger networks
        if G.number_of_nodes() >= 10:
            results['advanced_metrics'] = self._advanced_metrics(G)

        return results

    def _basic_network_stats(self, G: nx.Graph) -> Dict:
        """Calculate basic network statistics."""
        stats = {
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': round(nx.density(G), 6),
        }

        if G.number_of_edges() > 0:
            # Degree statistics
            degrees = [d for n, d in G.degree()]
            stats['degree_stats'] = {
                'mean': round(np.mean(degrees), 2),
                'median': int(np.median(degrees)),
                'max': max(degrees),
                'min': min(degrees)
            }

            # Connected components
            if not nx.is_connected(G):
                components = list(nx.connected_components(G))
                stats['connected_components'] = len(components)
                stats['largest_component_size'] = len(max(components, key=len))
                stats['largest_component_percentage'] = round(
                    len(max(components, key=len)) / G.number_of_nodes() * 100, 1
                )
            else:
                stats['connected_components'] = 1
                stats['largest_component_size'] = G.number_of_nodes()
                stats['largest_component_percentage'] = 100.0

        return stats

    def _centrality_measures(self, G: nx.Graph, top_n: int = 20) -> Dict:
        """Calculate centrality measures."""
        if G.number_of_nodes() == 0:
            return {}

        results = {}

        # Degree centrality
        degree_cent = nx.degree_centrality(G)
        results['degree'] = self._top_n_centrality(degree_cent, top_n)

        # For larger networks, calculate other centralities on largest component
        if G.number_of_edges() > 0:
            # Use largest connected component for path-based metrics
            if nx.is_connected(G):
                G_connected = G
            else:
                largest_cc = max(nx.connected_components(G), key=len)
                G_connected = G.subgraph(largest_cc).copy()

            if G_connected.number_of_nodes() > 1:
                # Betweenness centrality
                try:
                    betweenness = nx.betweenness_centrality(G_connected)
                    results['betweenness'] = self._top_n_centrality(betweenness, top_n)
                except Exception:
                    pass

                # Eigenvector centrality
                try:
                    eigenvector = nx.eigenvector_centrality(G_connected, max_iter=1000)
                    results['eigenvector'] = self._top_n_centrality(eigenvector, top_n)
                except Exception:
                    pass

                # PageRank
                try:
                    pagerank = nx.pagerank(G_connected)
                    results['pagerank'] = self._top_n_centrality(pagerank, top_n)
                except Exception:
                    pass

                # Closeness centrality
                try:
                    closeness = nx.closeness_centrality(G_connected)
                    results['closeness'] = self._top_n_centrality(closeness, top_n)
                except Exception:
                    pass

        return results

    def _top_n_centrality(self, centrality_dict: Dict, n: int) -> List[Dict]:
        """Get top N nodes by centrality."""
        sorted_nodes = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)
        return [
            {'node': node, 'centrality': round(score, 6)}
            for node, score in sorted_nodes[:n]
        ]

    def _detect_communities(self, G: nx.Graph) -> Dict:
        """Detect communities using Louvain algorithm."""
        if G.number_of_nodes() < 3 or G.number_of_edges() == 0:
            return {'error': 'Network too small for community detection'}

        results = {}

        if HAS_LOUVAIN:
            try:
                # Louvain community detection
                partition = community_louvain.best_partition(G)

                # Add community labels to nodes
                for node, community in partition.items():
                    G.nodes[node]['community'] = community

                # Community statistics
                communities = defaultdict(list)
                for node, comm in partition.items():
                    communities[comm].append(node)

                results['num_communities'] = len(communities)
                results['modularity'] = round(
                    community_louvain.modularity(partition, G), 4
                )

                # Community sizes
                community_sizes = {
                    comm: len(members)
                    for comm, members in sorted(communities.items())
                }
                results['community_sizes'] = community_sizes

                # Top nodes per community
                degree_cent = nx.degree_centrality(G)
                results['community_top_nodes'] = {}
                for comm, members in communities.items():
                    top_members = sorted(
                        members,
                        key=lambda x: degree_cent.get(x, 0),
                        reverse=True
                    )[:5]
                    results['community_top_nodes'][comm] = top_members

            except Exception as e:
                results['error'] = str(e)
        else:
            results['error'] = 'python-louvain not installed'

        return results

    def _advanced_metrics(self, G: nx.Graph) -> Dict:
        """Calculate advanced network metrics."""
        results = {}

        # Clustering coefficient
        try:
            results['clustering_coefficient'] = round(
                nx.average_clustering(G), 4
            )
        except Exception:
            pass

        # For connected graph, calculate diameter and average path length
        if nx.is_connected(G):
            try:
                results['diameter'] = nx.diameter(G)
                results['average_path_length'] = round(
                    nx.average_shortest_path_length(G), 4
                )
            except Exception:
                pass

            # Small-world coefficient (sigma)
            try:
                if G.number_of_nodes() <= 500:  # Only for smaller networks
                    sigma = nx.sigma(G, niter=10, nrand=5)
                    results['small_world_sigma'] = round(sigma, 4)
                    results['is_small_world'] = sigma > 1
            except Exception:
                pass
        else:
            # Calculate for largest component
            largest_cc = max(nx.connected_components(G), key=len)
            G_largest = G.subgraph(largest_cc).copy()
            if G_largest.number_of_nodes() > 2:
                try:
                    results['largest_cc_diameter'] = nx.diameter(G_largest)
                    results['largest_cc_avg_path'] = round(
                        nx.average_shortest_path_length(G_largest), 4
                    )
                except Exception:
                    pass

        # Assortativity
        try:
            results['degree_assortativity'] = round(
                nx.degree_assortativity_coefficient(G), 4
            )
        except Exception:
            pass

        return results

    def get_network(self, name: str) -> Optional[nx.Graph]:
        """Get a built network by name."""
        return self.networks.get(name)

    def export_network_edges(self, G: nx.Graph, output_path: str):
        """Export network edges to CSV."""
        edges = []
        for u, v, data in G.edges(data=True):
            edges.append({
                'source': u,
                'target': v,
                'weight': data.get('weight', 1)
            })
        pd.DataFrame(edges).to_csv(output_path, index=False)

    def export_network_nodes(self, G: nx.Graph, output_path: str):
        """Export network nodes with attributes to CSV."""
        nodes = []
        for node, data in G.nodes(data=True):
            node_data = {'id': node}
            node_data.update(data)
            nodes.append(node_data)
        pd.DataFrame(nodes).to_csv(output_path, index=False)


def run_network_analysis(df: pd.DataFrame, config: Optional[Dict] = None) -> Tuple[Dict, Dict]:
    """
    Convenience function to run all network analyses.

    Args:
        df: Cleaned DataFrame
        config: Configuration dictionary

    Returns:
        Tuple of (results dict, networks dict)
    """
    analyzer = NetworkAnalyzer(df, config)
    results = analyzer.run_all_analyses()
    return results, analyzer.networks
