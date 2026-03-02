"""Planetary Computer NAIP data fetching."""

import pystac_client
import planetary_computer

from config import NAIP_COLLECTION, NAIP_BBOX, NAIP_MAX_ITEMS


def open_catalog():
    """Open the Planetary Computer STAC catalog with automatic token signing."""
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    return catalog


def search_naip(catalog, bbox=None, max_items=None):
    """Search for NAIP items in the catalog."""
    bbox = bbox or NAIP_BBOX
    max_items = max_items or NAIP_MAX_ITEMS

    search = catalog.search(
        collections=NAIP_COLLECTION,
        bbox=bbox,
        max_items=max_items,
    )
    items = list(search.items())
    print(f"Found {len(items)} NAIP item(s) for bbox {bbox}.")
    return items


def sign_item(item):
    """Return a signed URL for the NAIP image asset."""
    return planetary_computer.sign(item.assets["image"].href)
