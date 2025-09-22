"""
Geocoding utilities for real estate project.
Provides geocoding functionality with caching and rate limiting.
"""

import os
import json
import sqlite3
import time
import logging
from typing import Tuple, Optional, Dict, Any
from pathlib import Path

import pandas as pd
import numpy as np
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from rich.console import Console
from rich.progress import Progress, TimeElapsedColumn, MofNCompleteColumn

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()


class GeocodeCache:
    """SQLite-based cache for geocoding results to avoid repeated API calls."""

    def __init__(self, cache_dir: str = "data/cache"):
        """Initialize the cache database.

        Args:
            cache_dir: Directory to store cache database
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "geocoding_cache.db"
        self._init_db()

    def _init_db(self):
        """Initialize the SQLite database for caching."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS geocode_cache (
                    address TEXT PRIMARY KEY,
                    latitude REAL,
                    longitude REAL,
                    formatted_address TEXT,
                    timestamp REAL,
                    success INTEGER
                )
            """)
            conn.commit()

    def get(self, address: str) -> Optional[Dict[str, Any]]:
        """Get cached geocoding result.

        Args:
            address: Address to look up

        Returns:
            Cached result if found, None otherwise
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT latitude, longitude, formatted_address, success FROM geocode_cache WHERE address = ?",
                (address,)
            )
            result = cursor.fetchone()

            if result:
                lat, lon, formatted_addr, success = result
                return {
                    'latitude': lat,
                    'longitude': lon,
                    'formatted_address': formatted_addr,
                    'success': bool(success)
                }
        return None

    def set(self, address: str, result: Dict[str, Any]):
        """Store geocoding result in cache.

        Args:
            address: Original address
            result: Geocoding result to cache
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO geocode_cache
                (address, latitude, longitude, formatted_address, timestamp, success)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                address,
                result.get('latitude'),
                result.get('longitude'),
                result.get('formatted_address'),
                time.time(),
                1 if result.get('success', False) else 0
            ))
            conn.commit()


class RateLimitedGeocoder:
    """Rate-limited geocoder with caching and error handling."""

    def __init__(self,
                 user_agent: str = "real_estate_project",
                 requests_per_second: float = 1.0,
                 timeout: int = 10,
                 cache_dir: str = "data/cache"):
        """Initialize the geocoder.

        Args:
            user_agent: User agent for API requests
            requests_per_second: Rate limit for API calls
            timeout: Timeout for each request in seconds
            cache_dir: Directory for cache storage
        """
        self.geolocator = Nominatim(
            user_agent=user_agent,
            timeout=timeout
        )
        self.min_delay = 1.0 / requests_per_second
        self.last_request_time = 0
        self.cache = GeocodeCache(cache_dir)

        logger.info(f"Initialized geocoder with {requests_per_second} req/sec limit")

    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_delay:
            sleep_time = self.min_delay - elapsed
            time.sleep(sleep_time)
        self.last_request_time = time.time()

    def geocode_address(self, address: str, country: str = "Argentina") -> Dict[str, Any]:
        """Geocode a single address with caching and error handling.

        Args:
            address: Address to geocode
            country: Country to restrict search to

        Returns:
            Dictionary with geocoding results
        """
        # Check cache first
        cache_key = f"{address}, {country}"
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result

        # Rate limit API calls
        self._rate_limit()

        result = {
            'latitude': None,
            'longitude': None,
            'formatted_address': None,
            'success': False
        }

        try:
            # Construct full address with country
            full_address = f"{address}, {country}"
            location = self.geolocator.geocode(full_address)

            if location:
                result.update({
                    'latitude': location.latitude,
                    'longitude': location.longitude,
                    'formatted_address': location.address,
                    'success': True
                })
                logger.debug(f"Successfully geocoded: {address}")
            else:
                logger.warning(f"No results found for: {address}")

        except GeocoderTimedOut:
            logger.warning(f"Timeout geocoding: {address}")
        except GeocoderServiceError as e:
            logger.error(f"Service error geocoding {address}: {e}")
        except Exception as e:
            logger.error(f"Unexpected error geocoding {address}: {e}")

        # Cache the result (even if unsuccessful)
        self.cache.set(cache_key, result)
        return result

    def geocode_batch(self, addresses: pd.Series,
                     show_progress: bool = True) -> pd.DataFrame:
        """Geocode a batch of addresses.

        Args:
            addresses: Series of addresses to geocode
            show_progress: Whether to show progress bar

        Returns:
            DataFrame with geocoding results
        """
        results = []
        unique_addresses = addresses.dropna().unique()

        console.print(f"Geocoding {len(unique_addresses)} unique addresses...")

        if show_progress:
            with Progress(
                *Progress.get_default_columns(),
                TimeElapsedColumn(),
                MofNCompleteColumn(),
                console=console
            ) as progress:
                task = progress.add_task("Geocoding...", total=len(unique_addresses))

                for address in unique_addresses:
                    result = self.geocode_address(str(address))
                    result['original_address'] = address
                    results.append(result)
                    progress.advance(task)
        else:
            for address in unique_addresses:
                result = self.geocode_address(str(address))
                result['original_address'] = address
                results.append(result)

        return pd.DataFrame(results)


def fill_missing_coordinates(df: pd.DataFrame,
                           address_columns: list = None,
                           lat_col: str = 'lat',
                           lon_col: str = 'lon') -> pd.DataFrame:
    """Fill missing coordinates using geocoding.

    Args:
        df: DataFrame with property data
        address_columns: List of columns to use for address construction
        lat_col: Name of latitude column
        lon_col: Name of longitude column

    Returns:
        DataFrame with filled coordinates
    """
    if address_columns is None:
        # Use available location columns
        address_columns = [col for col in ['l1', 'l2', 'l3', 'l4', 'l5', 'l6'] if col in df.columns]

    # Find rows with missing coordinates
    missing_coords = df[lat_col].isna() | df[lon_col].isna()
    missing_count = missing_coords.sum()

    if missing_count == 0:
        console.print("No missing coordinates found!")
        return df.copy()

    console.print(f"Found {missing_count} records with missing coordinates")

    # Construct addresses from available columns
    missing_df = df[missing_coords].copy()
    addresses = []

    for _, row in missing_df.iterrows():
        address_parts = []
        for col in address_columns:
            if pd.notna(row[col]) and str(row[col]).strip():
                address_parts.append(str(row[col]).strip())

        if address_parts:
            addresses.append(", ".join(address_parts))
        else:
            addresses.append(None)

    missing_df['constructed_address'] = addresses

    # Filter out rows without constructable addresses
    geocodable = missing_df['constructed_address'].notna()
    geocodable_df = missing_df[geocodable]

    if len(geocodable_df) == 0:
        console.print("No geocodable addresses found!")
        return df.copy()

    console.print(f"Geocoding {len(geocodable_df)} addresses...")

    # Geocode the addresses
    geocoder = RateLimitedGeocoder()
    geocoding_results = geocoder.geocode_batch(geocodable_df['constructed_address'])

    # Merge results back
    result_df = df.copy()
    success_count = 0

    for idx, (_, row) in enumerate(geocodable_df.iterrows()):
        if idx < len(geocoding_results):
            geocode_result = geocoding_results.iloc[idx]
            if geocode_result['success']:
                result_df.loc[row.name, lat_col] = geocode_result['latitude']
                result_df.loc[row.name, lon_col] = geocode_result['longitude']
                success_count += 1

    console.print(f"Successfully geocoded {success_count}/{len(geocodable_df)} addresses")

    # Log statistics
    final_missing = result_df[lat_col].isna() | result_df[lon_col].isna()
    console.print(f"Remaining missing coordinates: {final_missing.sum()}")

    return result_df


def validate_coordinates(df: pd.DataFrame,
                        lat_col: str = 'lat',
                        lon_col: str = 'lon',
                        country_bounds: Dict[str, Tuple[float, float]] = None) -> pd.DataFrame:
    """Validate coordinate ranges for a specific country.

    Args:
        df: DataFrame with coordinates
        lat_col: Name of latitude column
        lon_col: Name of longitude column
        country_bounds: Dict with 'lat' and 'lon' tuples for valid ranges

    Returns:
        DataFrame with invalid coordinates set to NaN
    """
    if country_bounds is None:
        # Default bounds for Argentina
        country_bounds = {
            'lat': (-55.0, -21.0),  # South to North
            'lon': (-73.5, -53.0)   # West to East
        }

    result_df = df.copy()

    # Only validate non-null coordinates
    valid_coords_mask = result_df[lat_col].notna() & result_df[lon_col].notna()

    if not valid_coords_mask.any():
        console.print("No valid coordinates found to validate")
        return result_df

    # Check latitude bounds
    lat_invalid = (
        (result_df[lat_col] < country_bounds['lat'][0]) |
        (result_df[lat_col] > country_bounds['lat'][1])
    ) & valid_coords_mask

    # Check longitude bounds
    lon_invalid = (
        (result_df[lon_col] < country_bounds['lon'][0]) |
        (result_df[lon_col] > country_bounds['lon'][1])
    ) & valid_coords_mask

    invalid_coords = lat_invalid | lon_invalid
    invalid_count = invalid_coords.sum()

    if invalid_count > 0:
        console.print(f"Found {invalid_count} records with invalid coordinates")
        result_df.loc[invalid_coords, [lat_col, lon_col]] = np.nan
        logger.info(f"Set {invalid_count} invalid coordinates to NaN")
    else:
        console.print("All coordinates are within valid bounds for Argentina")

    return result_df