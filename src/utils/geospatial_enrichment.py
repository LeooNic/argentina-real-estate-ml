"""
Geospatial enrichment utilities using OSMnx for POI extraction and distance calculations.
"""

import os
import json
import pickle
import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
import osmnx as ox
import networkx as nx
from scipy.spatial.distance import cdist
from sklearn.neighbors import BallTree
from rich.console import Console
from rich.progress import Progress, TimeElapsedColumn, MofNCompleteColumn

# Setup logging and console
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()

# Configure OSMnx (newer API)
try:
    ox.settings.use_cache = True
    ox.settings.log_console = True
except AttributeError:
    # Fallback for older versions
    try:
        ox.config(use_cache=True, log_console=True)
    except AttributeError:
        pass


class GeospatialEnricher:
    """Class for geospatial enrichment of real estate data using OSM data."""

    def __init__(self, cache_dir: str = "data/cache"):
        """Initialize the geospatial enricher.

        Args:
            cache_dir: Directory to store cached geospatial data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.poi_cache = {}
        self.graph_cache = {}

        # POI configurations for Buenos Aires and Argentina
        self.poi_configs = {
            'metro_stations': {
                'tags': {'railway': 'station', 'station': 'subway'},
                'backup_tags': {'public_transport': 'station', 'railway': 'subway_entrance'}
            },
            'train_stations': {
                'tags': {'railway': 'station'},
                'backup_tags': {'public_transport': 'station', 'railway': 'halt'}
            },
            'bus_stops': {
                'tags': {'highway': 'bus_stop'},
                'backup_tags': {'public_transport': 'platform', 'bus': 'yes'}
            },
            'hospitals': {
                'tags': {'amenity': 'hospital'},
                'backup_tags': {'healthcare': 'hospital', 'amenity': 'clinic'}
            },
            'parks': {
                'tags': {'leisure': 'park'},
                'backup_tags': {'landuse': 'recreation_ground', 'leisure': 'garden'}
            },
            'schools': {
                'tags': {'amenity': 'school'},
                'backup_tags': {'amenity': 'university', 'building': 'school'}
            },
            'shopping_malls': {
                'tags': {'shop': 'mall'},
                'backup_tags': {'amenity': 'marketplace', 'building': 'retail'}
            }
        }

    def _get_cache_path(self, area_name: str, poi_type: str) -> Path:
        """Get cache file path for POI data."""
        return self.cache_dir / f"{area_name}_{poi_type}_pois.pkl"

    def _load_poi_cache(self, area_name: str, poi_type: str) -> Optional[gpd.GeoDataFrame]:
        """Load POI data from cache."""
        cache_path = self._get_cache_path(area_name, poi_type)
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache for {poi_type}: {e}")
        return None

    def _save_poi_cache(self, area_name: str, poi_type: str, data: gpd.GeoDataFrame):
        """Save POI data to cache."""
        cache_path = self._get_cache_path(area_name, poi_type)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Cached {len(data)} {poi_type} POIs for {area_name}")
        except Exception as e:
            logger.warning(f"Failed to cache {poi_type}: {e}")

    def extract_pois(self, area_name: str, poi_type: str,
                    bbox: Tuple[float, float, float, float] = None) -> gpd.GeoDataFrame:
        """Extract POIs from OpenStreetMap.

        Args:
            area_name: Name of the area (e.g., "Buenos Aires, Argentina")
            poi_type: Type of POI to extract
            bbox: Bounding box (south, west, north, east) for limiting area

        Returns:
            GeoDataFrame with POI locations
        """
        # Check cache first
        cached_data = self._load_poi_cache(area_name, poi_type)
        if cached_data is not None:
            console.print(f"Loaded {len(cached_data)} {poi_type} from cache")
            return cached_data

        if poi_type not in self.poi_configs:
            raise ValueError(f"Unknown POI type: {poi_type}")

        config = self.poi_configs[poi_type]
        console.print(f"Extracting {poi_type} POIs for {area_name}...")

        pois = gpd.GeoDataFrame()

        try:
            # Try primary tags first
            if bbox:
                # Use newer API format
                north, south, east, west = bbox[2], bbox[0], bbox[3], bbox[1]
                pois = ox.features_from_bbox(
                    north, south, east, west,
                    tags=config['tags']
                )
            else:
                pois = ox.features_from_place(area_name, tags=config['tags'])

            console.print(f"Found {len(pois)} {poi_type} with primary tags")

        except Exception as e:
            logger.warning(f"Primary tags failed for {poi_type}: {e}")
            # Try alternative function names
            try:
                if bbox:
                    north, south, east, west = bbox[2], bbox[0], bbox[3], bbox[1]
                    pois = ox.geometries.geometries_from_bbox(
                        north, south, east, west,
                        tags=config['tags']
                    )
                else:
                    pois = ox.geometries.geometries_from_place(area_name, tags=config['tags'])

                console.print(f"Found {len(pois)} {poi_type} with primary tags (alternative API)")
            except Exception as e2:
                logger.warning(f"Alternative API also failed for {poi_type}: {e2}")

        # Try backup tags if primary didn't work or gave few results
        if len(pois) < 10:  # Threshold for "few results"
            try:
                if bbox:
                    north, south, east, west = bbox[2], bbox[0], bbox[3], bbox[1]
                    backup_pois = ox.features_from_bbox(
                        north, south, east, west,
                        tags=config['backup_tags']
                    )
                else:
                    backup_pois = ox.features_from_place(area_name, tags=config['backup_tags'])

                if len(backup_pois) > 0:
                    pois = pd.concat([pois, backup_pois], ignore_index=True)
                    console.print(f"Added {len(backup_pois)} {poi_type} with backup tags")

            except Exception as e:
                logger.warning(f"Backup tags failed for {poi_type}: {e}")
                # Try alternative API for backup
                try:
                    if bbox:
                        north, south, east, west = bbox[2], bbox[0], bbox[3], bbox[1]
                        backup_pois = ox.geometries.geometries_from_bbox(
                            north, south, east, west,
                            tags=config['backup_tags']
                        )
                    else:
                        backup_pois = ox.geometries.geometries_from_place(area_name, tags=config['backup_tags'])

                    if len(backup_pois) > 0:
                        pois = pd.concat([pois, backup_pois], ignore_index=True)
                        console.print(f"Added {len(backup_pois)} {poi_type} with backup tags (alternative API)")
                except Exception as e2:
                    logger.warning(f"Alternative backup API also failed for {poi_type}: {e2}")

        if len(pois) == 0:
            logger.warning(f"No {poi_type} POIs found for {area_name}")
            pois = gpd.GeoDataFrame(columns=['geometry'], crs='EPSG:4326')
        else:
            # Clean and process the POIs
            pois = self._process_pois(pois)

        # Cache the results
        self._save_poi_cache(area_name, poi_type, pois)

        console.print(f"Extracted {len(pois)} {poi_type} POIs")
        return pois

    def _process_pois(self, pois: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Process and clean POI data."""
        # Convert to points (centroids for non-point geometries)
        pois = pois.copy()

        # Filter to points or convert to centroids
        if not pois.empty:
            # Keep only relevant columns and ensure geometry
            essential_cols = ['geometry']
            if 'name' in pois.columns:
                essential_cols.append('name')
            if 'amenity' in pois.columns:
                essential_cols.append('amenity')

            available_cols = [col for col in essential_cols if col in pois.columns]
            pois = pois[available_cols]

            # Convert all geometries to points (centroids)
            pois['geometry'] = pois['geometry'].centroid

            # Remove duplicates based on location (within 10m)
            pois = self._remove_duplicate_locations(pois, threshold_meters=10)

            # Ensure CRS is WGS84
            if pois.crs != 'EPSG:4326':
                pois = pois.to_crs('EPSG:4326')

        return pois

    def _remove_duplicate_locations(self, gdf: gpd.GeoDataFrame,
                                  threshold_meters: float = 10) -> gpd.GeoDataFrame:
        """Remove POIs that are too close to each other."""
        if len(gdf) <= 1:
            return gdf

        # Convert to projected CRS for distance calculation
        projected_gdf = gdf.to_crs('EPSG:3857')  # Web Mercator

        # Extract coordinates
        coords = np.array([[geom.x, geom.y] for geom in projected_gdf.geometry])

        # Find duplicates using distance threshold
        to_keep = []
        used = set()

        for i, coord in enumerate(coords):
            if i in used:
                continue

            to_keep.append(i)

            # Mark nearby points as used
            distances = np.sqrt(np.sum((coords - coord) ** 2, axis=1))
            nearby = np.where(distances < threshold_meters)[0]
            used.update(nearby)

        return gdf.iloc[to_keep].reset_index(drop=True)

    def calculate_haversine_distance(self, lat1: np.ndarray, lon1: np.ndarray,
                                   lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
        """Calculate Haversine distance between points.

        Args:
            lat1, lon1: Arrays of first set of coordinates
            lat2, lon2: Arrays of second set of coordinates

        Returns:
            Array of distances in kilometers
        """
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))

        # Earth's radius in kilometers
        r = 6371

        return c * r

    def calculate_poi_distances(self, properties_df: pd.DataFrame,
                              pois_gdf: gpd.GeoDataFrame,
                              lat_col: str = 'lat',
                              lon_col: str = 'lon') -> pd.Series:
        """Calculate minimum distance from each property to nearest POI.

        Args:
            properties_df: DataFrame with property coordinates
            pois_gdf: GeoDataFrame with POI locations
            lat_col: Name of latitude column
            lon_col: Name of longitude column

        Returns:
            Series of minimum distances in kilometers
        """
        if pois_gdf.empty:
            return pd.Series(np.nan, index=properties_df.index)

        # Extract POI coordinates
        poi_coords = np.array([[geom.y, geom.x] for geom in pois_gdf.geometry])

        # Extract property coordinates (filter out NaN)
        valid_props = properties_df[[lat_col, lon_col]].dropna()

        if valid_props.empty:
            return pd.Series(np.nan, index=properties_df.index)

        prop_coords = valid_props.values

        # Calculate distances using Haversine formula
        distances = []
        for prop_coord in prop_coords:
            prop_dists = self.calculate_haversine_distance(
                np.full(len(poi_coords), prop_coord[0]),
                np.full(len(poi_coords), prop_coord[1]),
                poi_coords[:, 0],
                poi_coords[:, 1]
            )
            distances.append(np.min(prop_dists))

        # Create result series with NaN for invalid coordinates
        result = pd.Series(np.nan, index=properties_df.index)
        result.loc[valid_props.index] = distances

        return result

    def calculate_poi_density(self, properties_df: pd.DataFrame,
                            pois_gdf: gpd.GeoDataFrame,
                            radius_km: float = 1.0,
                            lat_col: str = 'lat',
                            lon_col: str = 'lon') -> pd.Series:
        """Calculate POI density within radius of each property.

        Args:
            properties_df: DataFrame with property coordinates
            pois_gdf: GeoDataFrame with POI locations
            radius_km: Radius in kilometers
            lat_col: Name of latitude column
            lon_col: Name of longitude column

        Returns:
            Series of POI counts within radius
        """
        if pois_gdf.empty:
            return pd.Series(0, index=properties_df.index)

        # Extract coordinates
        poi_coords = np.array([[geom.y, geom.x] for geom in pois_gdf.geometry])
        valid_props = properties_df[[lat_col, lon_col]].dropna()

        if valid_props.empty:
            return pd.Series(0, index=properties_df.index)

        prop_coords = valid_props.values

        # Calculate densities
        densities = []
        for prop_coord in prop_coords:
            distances = self.calculate_haversine_distance(
                np.full(len(poi_coords), prop_coord[0]),
                np.full(len(poi_coords), prop_coord[1]),
                poi_coords[:, 0],
                poi_coords[:, 1]
            )
            density = np.sum(distances <= radius_km)
            densities.append(density)

        # Create result series
        result = pd.Series(0, index=properties_df.index)
        result.loc[valid_props.index] = densities

        return result

    def enrich_with_pois(self, df: pd.DataFrame,
                        area_name: str = "Buenos Aires, Argentina",
                        bbox: Tuple[float, float, float, float] = None,
                        lat_col: str = 'lat',
                        lon_col: str = 'lon') -> pd.DataFrame:
        """Enrich property data with POI-based features.

        Args:
            df: DataFrame with property data
            area_name: Name of area for POI extraction
            bbox: Optional bounding box to limit POI extraction
            lat_col: Name of latitude column
            lon_col: Name of longitude column

        Returns:
            DataFrame with POI features added
        """
        console.print(f"Starting POI enrichment for {len(df)} properties...")

        result_df = df.copy()

        # Define POI types to extract
        poi_types = ['metro_stations', 'train_stations', 'hospitals', 'parks', 'schools']

        with Progress(
            *Progress.get_default_columns(),
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            console=console
        ) as progress:

            task = progress.add_task("Enriching with POIs...", total=len(poi_types) * 2)

            for poi_type in poi_types:
                # Extract POIs
                pois_gdf = self.extract_pois(area_name, poi_type, bbox)
                progress.advance(task)

                # Calculate minimum distances
                min_dist_col = f"dist_{poi_type.replace('_stations', '').replace('_', '')}_min"
                result_df[min_dist_col] = self.calculate_poi_distances(
                    result_df, pois_gdf, lat_col, lon_col
                )

                # Calculate density for parks and schools
                if poi_type in ['parks', 'schools']:
                    density_col = f"poi_{poi_type}_density"
                    result_df[density_col] = self.calculate_poi_density(
                        result_df, pois_gdf, radius_km=1.0, lat_col=lat_col, lon_col=lon_col
                    )

                progress.advance(task)

                # Log statistics
                if min_dist_col in result_df.columns:
                    valid_dists = result_df[min_dist_col].dropna()
                    if len(valid_dists) > 0:
                        console.print(
                            f"{poi_type}: min={valid_dists.min():.2f}km, "
                            f"mean={valid_dists.mean():.2f}km, "
                            f"max={valid_dists.max():.2f}km"
                        )

        console.print("POI enrichment completed!")
        return result_df


def get_argentina_bbox() -> Tuple[float, float, float, float]:
    """Get bounding box for Argentina.

    Returns:
        Tuple of (south, west, north, east) coordinates
    """
    return (-55.0, -73.5, -21.0, -53.0)


def get_buenos_aires_bbox() -> Tuple[float, float, float, float]:
    """Get bounding box for Buenos Aires metropolitan area.

    Returns:
        Tuple of (south, west, north, east) coordinates
    """
    return (-35.0, -58.6, -34.3, -58.0)