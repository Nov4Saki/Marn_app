"""
tools/recommend_tool.py
───────────────────────
LangChain @tool wrapper around the KNN-based apartment recommendation engine.

This replaces the raw OpenAI function-calling schema that was defined manually
in the notebook (the TOOLS list with the hand-written JSON schema).  LangChain
infers the JSON schema automatically from the function signature + docstring.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool

# The DataBundle is injected at startup via set_data_bundle(); this pattern
# avoids circular imports and makes the tool unit-testable with mock data.
_service = None

def set_recommendation_service(service) -> None:
    """Call this once at app startup to inject the RecommendationService."""
    global _service
    _service = service


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


@tool
def recommend_apartments(
    price: Optional[float] = None,
    area: Optional[float] = None,
    bedrooms: Optional[int] = None,
    bathrooms: Optional[int] = None,
    city: Optional[str] = None,
    property_type: Optional[str] = None,
    furnished: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """Search the apartment database and return the most similar rental listings.

    Call this tool whenever the user asks to search, find, or recommend
    apartments. At least ONE of city, price, or property_type must be provided.

    Args:
        price: Desired monthly rent in EGP. Omit or pass null if unknown.
        area: Desired apartment size in square metres. Omit or pass null if unknown.
        bedrooms: Number of bedrooms wanted. Omit or pass null if unknown.
        bathrooms: Number of bathrooms wanted. Omit or pass null if unknown.
        city: City name in lowercase, e.g. 'cairo', 'giza', 'alexandria',
              'red sea', 'port said'. Omit or pass null if unknown.
        property_type: One of 'apartment', 'studio', 'duplex', 'penthouse'.
              Omit or pass null if unknown.
        furnished: 'yes' or 'no'. Omit or pass null if unknown.
        top_k: Number of results to return (default 5, max 10).

    Returns:
        A markdown-formatted table of the best matching apartments,
        plus a short summary line.
    """

    if _service is None:
        return "⚠️ Recommendation engine is not initialised. Please restart the app."

    top_k = max(1, min(top_k, 10))  # clamp 1–10

    results = _service.search_by_criteria(
        price=price, area=area, bedrooms=bedrooms, bathrooms=bathrooms,
        city=city, property_type=property_type, furnished=furnished,
        top_k=top_k
    )

    if not results:
        return (
            "❌ **No apartments found** matching those filters.\n\n"
            "Try relaxing the city, type, or furnished constraints."
        )

    # ── 4. Format results as a markdown table ─────────────────────────────────
    result_rows = pd.DataFrame(results)
    display_cols = [
        "unified_id", "type", "price", "area", "bedrooms",
        "bathrooms", "city", "region", "furnished",
    ]
    result_rows = result_rows[display_cols]

    # Tidy up column names for display
    result_rows = result_rows.rename(
        columns={
            "unified_id": "ID",
            "type": "Type",
            "price": "Price (EGP)",
            "area": "Area (m²)",
            "bedrooms": "Beds",
            "bathrooms": "Baths",
            "city": "City",
            "region": "Region",
            "furnished": "Furnished",
        }
    )

    # Round numeric cols
    for col in ["Price (EGP)", "Area (m²)", "Beds", "Baths"]:
        result_rows[col] = result_rows[col].apply(
            lambda v: f"{v:,.0f}" if pd.notna(v) else "—"
        )

    md_table = result_rows.to_markdown(index=False)

    header = (
        f"**Found {len(results)} matching apartments**:\n\n"
    )
    return header + md_table
