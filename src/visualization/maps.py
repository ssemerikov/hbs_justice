"""
Geographic Visualization Module

Creates world maps and geographic visualizations.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Optional, List

try:
    import folium
    from folium.plugins import HeatMap
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# Country coordinates for mapping
COUNTRY_COORDS = {
    'United States': (39.8283, -98.5795),
    'United Kingdom': (55.3781, -3.4360),
    'China': (35.8617, 104.1954),
    'Germany': (51.1657, 10.4515),
    'France': (46.2276, 2.2137),
    'Canada': (56.1304, -106.3468),
    'Australia': (-25.2744, 133.7751),
    'Spain': (40.4637, -3.7492),
    'Italy': (41.8719, 12.5674),
    'Netherlands': (52.1326, 5.2913),
    'Brazil': (-14.2350, -51.9253),
    'Japan': (36.2048, 138.2529),
    'South Korea': (35.9078, 127.7669),
    'Sweden': (60.1282, 18.6435),
    'Switzerland': (46.8182, 8.2275),
    'India': (20.5937, 78.9629),
    'Mexico': (23.6345, -102.5528),
    'South Africa': (-30.5595, 22.9375),
    'Russia': (61.5240, 105.3188),
    'Belgium': (50.5039, 4.4699),
    'Norway': (60.4720, 8.4689),
    'Denmark': (56.2639, 9.5018),
    'Finland': (61.9241, 25.7482),
    'Austria': (47.5162, 14.5501),
    'Israel': (31.0461, 34.8516),
    'Portugal': (39.3999, -8.2245),
    'Turkey': (38.9637, 35.2433),
    'Poland': (51.9194, 19.1451),
    'Taiwan': (23.6978, 120.9605),
    'Singapore': (1.3521, 103.8198),
    'Hong Kong': (22.3193, 114.1694),
    'New Zealand': (-40.9006, 174.8860),
    'Ireland': (53.1424, -7.6921),
    'Greece': (39.0742, 21.8243),
    'Czech Republic': (49.8175, 15.4730),
    'Argentina': (-38.4161, -63.6167),
    'Chile': (-35.6751, -71.5430),
    'Colombia': (4.5709, -74.2973),
    'Malaysia': (4.2105, 101.9758),
    'Thailand': (15.8700, 100.9925),
    'Indonesia': (-0.7893, 113.9213),
    'Philippines': (12.8797, 121.7740),
    'Vietnam': (14.0583, 108.2772),
    'Nigeria': (9.0820, 8.6753),
    'Egypt': (26.8206, 30.8025),
    'Kenya': (-0.0236, 37.9062),
    'Pakistan': (30.3753, 69.3451),
    'Ukraine': (48.3794, 31.1656),
    'Hungary': (47.1625, 19.5033),
    'Romania': (45.9432, 24.9668),
}

# ISO country codes for choropleth
COUNTRY_ISO = {
    'United States': 'USA',
    'United Kingdom': 'GBR',
    'China': 'CHN',
    'Germany': 'DEU',
    'France': 'FRA',
    'Canada': 'CAN',
    'Australia': 'AUS',
    'Spain': 'ESP',
    'Italy': 'ITA',
    'Netherlands': 'NLD',
    'Brazil': 'BRA',
    'Japan': 'JPN',
    'South Korea': 'KOR',
    'Sweden': 'SWE',
    'Switzerland': 'CHE',
    'India': 'IND',
    'Mexico': 'MEX',
    'South Africa': 'ZAF',
    'Russia': 'RUS',
    'Belgium': 'BEL',
    'Norway': 'NOR',
    'Denmark': 'DNK',
    'Finland': 'FIN',
    'Austria': 'AUT',
    'Israel': 'ISR',
    'Portugal': 'PRT',
    'Turkey': 'TUR',
    'Poland': 'POL',
    'Taiwan': 'TWN',
    'Singapore': 'SGP',
    'Hong Kong': 'HKG',
    'New Zealand': 'NZL',
    'Ireland': 'IRL',
    'Greece': 'GRC',
    'Czech Republic': 'CZE',
    'Argentina': 'ARG',
    'Chile': 'CHL',
    'Colombia': 'COL',
    'Malaysia': 'MYS',
    'Thailand': 'THA',
    'Indonesia': 'IDN',
    'Philippines': 'PHL',
    'Vietnam': 'VNM',
    'Nigeria': 'NGA',
    'Egypt': 'EGY',
    'Kenya': 'KEN',
    'Pakistan': 'PAK',
    'Ukraine': 'UKR',
    'Hungary': 'HUN',
    'Romania': 'ROU',
}


class GeoVisualizer:
    """Creates geographic visualizations."""

    def __init__(self, output_dir: str, config: Optional[Dict] = None):
        """
        Initialize geographic visualizer.

        Args:
            output_dir: Directory to save visualizations
            config: Configuration dictionary
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}

    def create_choropleth_map(self, geo_data: Dict) -> Optional[str]:
        """Create choropleth world map of publication distribution."""
        if not HAS_PLOTLY:
            print("plotly not installed, skipping choropleth map")
            return None

        country_dist = geo_data.get('country_distribution', {})

        if not country_dist:
            return None

        # Convert to DataFrame
        data = []
        for country, count in country_dist.items():
            iso = COUNTRY_ISO.get(country)
            if iso:
                data.append({
                    'country': country,
                    'iso_alpha': iso,
                    'publications': count
                })

        if not data:
            return None

        df = pd.DataFrame(data)

        # Create choropleth
        fig = px.choropleth(
            df,
            locations='iso_alpha',
            color='publications',
            hover_name='country',
            color_continuous_scale='Blues',
            title='Global Distribution of Publications'
        )

        fig.update_layout(
            geo=dict(
                showframe=False,
                showcoastlines=True,
                projection_type='natural earth'
            ),
            width=1200,
            height=600,
            margin=dict(l=0, r=0, t=50, b=0)
        )

        # Save as HTML
        output_path = self.output_dir / 'fig3_geography.html'
        fig.write_html(str(output_path))

        # Also save as PNG if kaleido is available
        try:
            png_path = self.output_dir / 'fig3_geography.png'
            fig.write_image(str(png_path), scale=2)
            print(f"Saved map: {png_path}")
        except Exception:
            pass

        print(f"Saved map: {output_path}")
        return str(output_path)

    def create_marker_map(self, geo_data: Dict) -> Optional[str]:
        """Create interactive marker map with folium."""
        if not HAS_FOLIUM:
            print("folium not installed, skipping marker map")
            return None

        country_dist = geo_data.get('country_distribution', {})

        if not country_dist:
            return None

        # Create base map
        m = folium.Map(
            location=[20, 0],
            zoom_start=2,
            tiles='cartodbpositron'
        )

        # Add markers for each country
        max_count = max(country_dist.values())

        for country, count in country_dist.items():
            coords = COUNTRY_COORDS.get(country)
            if coords:
                # Scale radius based on count
                radius = 5 + (count / max_count) * 30

                folium.CircleMarker(
                    location=coords,
                    radius=radius,
                    popup=f"{country}: {count} publications",
                    tooltip=country,
                    color='#3186cc',
                    fill=True,
                    fill_color='#3186cc',
                    fill_opacity=0.6
                ).add_to(m)

        # Add legend
        legend_html = '''
        <div style="position: fixed; bottom: 50px; left: 50px; z-index: 1000;
                    background-color: white; padding: 10px; border-radius: 5px;
                    border: 2px solid grey;">
            <p><strong>Publication Count</strong></p>
            <p>Circle size indicates number of publications</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))

        # Save
        output_path = self.output_dir / 'fig3_geography_markers.html'
        m.save(str(output_path))
        print(f"Saved map: {output_path}")

        return str(output_path)

    def create_collaboration_map(self, geo_data: Dict, df: pd.DataFrame) -> Optional[str]:
        """Create map showing international collaborations."""
        if not HAS_PLOTLY:
            return None

        # Get international collaborations
        if 'countries_cleaned' not in df.columns:
            return None

        # Count collaboration pairs
        from collections import Counter
        from itertools import combinations

        collab_pairs = Counter()

        for _, row in df.iterrows():
            countries = row.get('countries_cleaned', [])
            if countries and len(countries) >= 2:
                for c1, c2 in combinations(sorted(set(countries)), 2):
                    collab_pairs[(c1, c2)] += 1

        if not collab_pairs:
            return None

        # Create figure
        fig = go.Figure()

        # Add country markers
        country_counts = geo_data.get('country_distribution', {})
        max_count = max(country_counts.values()) if country_counts else 1

        for country, count in country_counts.items():
            coords = COUNTRY_COORDS.get(country)
            if coords:
                fig.add_trace(go.Scattergeo(
                    lon=[coords[1]],
                    lat=[coords[0]],
                    text=f"{country}: {count}",
                    mode='markers',
                    marker=dict(
                        size=5 + (count / max_count) * 20,
                        color='blue',
                        opacity=0.7
                    ),
                    name=country,
                    showlegend=False
                ))

        # Add collaboration lines
        for (c1, c2), count in collab_pairs.most_common(50):
            coords1 = COUNTRY_COORDS.get(c1)
            coords2 = COUNTRY_COORDS.get(c2)

            if coords1 and coords2:
                fig.add_trace(go.Scattergeo(
                    lon=[coords1[1], coords2[1]],
                    lat=[coords1[0], coords2[0]],
                    mode='lines',
                    line=dict(
                        width=1 + count * 0.5,
                        color='red'
                    ),
                    opacity=0.4,
                    showlegend=False
                ))

        fig.update_layout(
            title='International Research Collaborations',
            geo=dict(
                showframe=False,
                showcoastlines=True,
                projection_type='natural earth'
            ),
            width=1200,
            height=600,
            margin=dict(l=0, r=0, t=50, b=0)
        )

        output_path = self.output_dir / 'fig_collaboration_map.html'
        fig.write_html(str(output_path))
        print(f"Saved map: {output_path}")

        return str(output_path)

    def generate_all_maps(self, geo_data: Dict, df: pd.DataFrame = None) -> List[str]:
        """Generate all geographic visualizations."""
        generated = []

        # Choropleth map
        path = self.create_choropleth_map(geo_data)
        if path:
            generated.append(path)

        # Marker map
        path = self.create_marker_map(geo_data)
        if path:
            generated.append(path)

        # Collaboration map
        if df is not None:
            path = self.create_collaboration_map(geo_data, df)
            if path:
                generated.append(path)

        return generated
