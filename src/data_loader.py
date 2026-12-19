import pandas as pd
import re
from pathlib import Path
from urllib.parse import urlparse


def clean_number(value):
    """
    Convert values such as:
    4.5 -> 4.5
    ₹2,000 -> 2000
    2,000 -> 2000
    """

    if pd.isna(value):
        return None

    value = str(value)

    value = re.sub(r"[₹,\s]", "", value)

    match = re.search(r"\d+(\.\d+)?", value)

    if match:
        return float(match.group())

    return None


def extract_area(url, restaurant_name):
    """
    Extract the locality/area from the Zomato URL.

    Example:
    /kanpur/amritsari-haveli-lajpat-nagar/info

    -> Lajpat Nagar
    """

    if not isinstance(url, str):
        return "Kanpur"

    url_lower = url.lower()

    # Known localities from the current dataset
    area_map = {
        "lajpat-nagar": "Lajpat Nagar",
        "mall-road": "Mall Road",
        "swaroop-nagar": "Swaroop Nagar",
        "shastri-nagar": "Shastri Nagar",
        "tilak-nagar": "Tilak Nagar",
        "fazalganj": "Fazalganj",
        "ashok-nagar": "Ashok Nagar",
    }

    for key, area in area_map.items():

        if key in url_lower:
            return area

    return "Kanpur"


def load_and_preprocess_data(csv_path):

    csv_path = Path(csv_path)

    if not csv_path.exists():

        raise FileNotFoundError(
            f"CSV file not found at: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    # -----------------------------------------------------
    # Standardize column names
    # -----------------------------------------------------

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    # -----------------------------------------------------
    # Numeric rating
    # -----------------------------------------------------

    df["rating_value"] = df["ratings"].apply(
        clean_number
    )

    # -----------------------------------------------------
    # Numeric price
    # -----------------------------------------------------

    df["price_value"] = df["price for one"].apply(
        clean_number
    )

    # -----------------------------------------------------
    # Area / locality
    # -----------------------------------------------------

    df["location"] = df.apply(
        lambda row: extract_area(
            row["links"],
            row["names"]
        ),
        axis=1
    )

    # -----------------------------------------------------
    # Clean text columns
    # -----------------------------------------------------

    df["names"] = (
        df["names"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    df["cuisine"] = (
        df["cuisine"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    df["links"] = (
        df["links"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # -----------------------------------------------------
    # Search text
    # -----------------------------------------------------

    df["search_text"] = df.apply(
        lambda row: (
            f"Restaurant: {row['names']}. "
            f"Cuisine: {row['cuisine']}. "
            f"Rating: {row['rating_value']}. "
            f"Price: {row['price_value']} rupees for two. "
            f"Location: {row['location']}. "
            f"Kanpur restaurant."
        ),
        axis=1
    )

    return df