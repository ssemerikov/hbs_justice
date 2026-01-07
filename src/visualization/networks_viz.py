"""
Network Visualization Module

Creates interactive network visualizations using pyvis.
"""

import networkx as nx
from pathlib import Path
from typing import Dict, Optional, List

try:
    from pyvis.network import Network
    HAS_PYVIS = True
except ImportError:
    HAS_PYVIS = False


class NetworkVisualizer:
    """Creates interactive network visualizations."""

    def __init__(self, output_dir: str, config: Optional[Dict] = None):
        """
        Initialize network visualizer.

        Args:
            output_dir: Directory to save HTML files
            config: Configuration dictionary
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}

    def visualize_network(
        self,
        G: nx.Graph,
        filename: str,
        title: str = "Network Visualization",
        node_size_attr: str = None,
        node_color_attr: str = None,
        physics: bool = True,
        height: str = "800px",
        width: str = "100%"
    ) -> Optional[str]:
        """
        Create interactive network visualization.

        Args:
            G: NetworkX graph
            filename: Output filename (without .html)
            title: Visualization title
            node_size_attr: Node attribute for sizing
            node_color_attr: Node attribute for coloring
            physics: Enable physics simulation
            height: Height of visualization
            width: Width of visualization

        Returns:
            Path to saved HTML file
        """
        if not HAS_PYVIS:
            print("pyvis not installed, skipping network visualization")
            return None

        if G.number_of_nodes() == 0:
            print(f"Empty network, skipping: {filename}")
            return None

        # Create pyvis network
        net = Network(
            height=height,
            width=width,
            bgcolor="#ffffff",
            font_color="black",
            notebook=False
        )

        net.heading = title

        # Configure physics
        if physics:
            net.barnes_hut(
                gravity=-5000,
                central_gravity=0.3,
                spring_length=200,
                spring_strength=0.01,
                damping=0.09
            )
        else:
            net.toggle_physics(False)

        # Calculate node sizes if attribute specified
        if node_size_attr:
            sizes = {}
            for node, data in G.nodes(data=True):
                value = data.get(node_size_attr, 1)
                sizes[node] = value

            # Normalize sizes
            max_size = max(sizes.values()) if sizes else 1
            min_size = min(sizes.values()) if sizes else 1
            size_range = max_size - min_size if max_size != min_size else 1

            for node in sizes:
                # Scale to 10-50 range
                sizes[node] = 10 + ((sizes[node] - min_size) / size_range) * 40
        else:
            sizes = {node: 20 for node in G.nodes()}

        # Get communities for coloring
        if node_color_attr == 'community':
            communities = nx.get_node_attributes(G, 'community')
            unique_communities = set(communities.values())
            color_palette = self._generate_colors(len(unique_communities))
            community_colors = {c: color_palette[i] for i, c in enumerate(unique_communities)}
            colors = {node: community_colors.get(communities.get(node, 0), '#97c2fc')
                     for node in G.nodes()}
        elif node_color_attr:
            # Use attribute value for coloring
            colors = {}
            for node, data in G.nodes(data=True):
                colors[node] = data.get(node_color_attr, '#97c2fc')
        else:
            colors = {node: '#97c2fc' for node in G.nodes()}

        # Add nodes
        for node, data in G.nodes(data=True):
            label = str(data.get('label', node))[:30]  # Truncate long labels
            title_text = self._format_node_title(node, data)

            net.add_node(
                node,
                label=label,
                title=title_text,
                size=sizes.get(node, 20),
                color=colors.get(node, '#97c2fc')
            )

        # Add edges
        for u, v, data in G.edges(data=True):
            weight = data.get('weight', 1)
            net.add_edge(u, v, value=weight, title=f"Weight: {weight}")

        # Configure options
        net.set_options("""
        var options = {
            "nodes": {
                "font": {
                    "size": 12
                },
                "borderWidth": 1,
                "borderWidthSelected": 2
            },
            "edges": {
                "color": {
                    "inherit": true
                },
                "smooth": {
                    "type": "continuous"
                }
            },
            "interaction": {
                "hover": true,
                "navigationButtons": true,
                "keyboard": true
            },
            "physics": {
                "enabled": %s,
                "barnesHut": {
                    "gravitationalConstant": -5000,
                    "centralGravity": 0.3,
                    "springLength": 200
                }
            }
        }
        """ % str(physics).lower())

        # Save
        output_path = self.output_dir / f"{filename}.html"
        net.save_graph(str(output_path))
        print(f"Saved network: {output_path}")

        return str(output_path)

    def _format_node_title(self, node: str, data: Dict) -> str:
        """Format node hover title."""
        lines = [f"<b>{node}</b>"]

        for key, value in data.items():
            if key != 'label':
                if isinstance(value, float):
                    lines.append(f"{key}: {value:.4f}")
                else:
                    lines.append(f"{key}: {value}")

        return "<br>".join(lines)

    def _generate_colors(self, n: int) -> List[str]:
        """Generate n distinct colors."""
        colors = [
            '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
            '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#fabebe',
            '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000',
            '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080'
        ]
        return colors[:n] if n <= len(colors) else colors * (n // len(colors) + 1)

    def visualize_coauthorship(self, G: nx.Graph) -> Optional[str]:
        """Create co-authorship network visualization."""
        return self.visualize_network(
            G,
            filename="coauthorship",
            title="Co-authorship Network",
            node_size_attr="papers",
            node_color_attr="community",
            physics=True
        )

    def visualize_keywords(self, G: nx.Graph) -> Optional[str]:
        """Create keyword co-occurrence network visualization."""
        return self.visualize_network(
            G,
            filename="keywords",
            title="Keyword Co-occurrence Network",
            node_size_attr="frequency",
            node_color_attr="community",
            physics=True
        )

    def visualize_cocitation(self, G: nx.Graph) -> Optional[str]:
        """Create co-citation network visualization."""
        return self.visualize_network(
            G,
            filename="cocitation",
            title="Co-citation Network",
            node_size_attr="citations",
            node_color_attr="community",
            physics=True
        )

    def visualize_coupling(self, G: nx.Graph) -> Optional[str]:
        """Create bibliographic coupling network visualization."""
        return self.visualize_network(
            G,
            filename="coupling",
            title="Bibliographic Coupling Network",
            node_color_attr="community",
            physics=True
        )

    def generate_all_networks(self, networks: Dict) -> List[str]:
        """Generate all network visualizations."""
        generated = []

        if 'coauthorship' in networks:
            path = self.visualize_coauthorship(networks['coauthorship'])
            if path:
                generated.append(path)

        if 'keywords' in networks:
            path = self.visualize_keywords(networks['keywords'])
            if path:
                generated.append(path)

        if 'cocitation' in networks:
            path = self.visualize_cocitation(networks['cocitation'])
            if path:
                generated.append(path)

        if 'coupling' in networks:
            path = self.visualize_coupling(networks['coupling'])
            if path:
                generated.append(path)

        return generated
