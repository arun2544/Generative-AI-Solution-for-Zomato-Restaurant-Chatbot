
import pandas as pd
import re
from pathlib import Path


def clean_number(value):
    """
    Convert values into numeric values.

    Examples:
    4.5             -> 4.5
    ₹2,000          -> 2000.0
    2,000           -> 2000.0
    Missing value   -> None
    """

    if pd.isna(value):
        return None

    value = str(value)

    # Keep only digits and decimal points
    value = re.sub(r"[^\d.]", "", value)

    try:
        return float(value) if value else None
    except ValueError:
        return None


def extract_area(url, restaurant_name=None):
    """
    Extract locality only when it is identifiable
    from the restaurant URL.

    Never invent a locality for missing URLs.
    """

    if pd.isna(url) or not isinstance(url, str):
        return "Not available"

    url_lower = url.lower()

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

    return "Not available"


def load_and_preprocess_data(csv_path):

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found at: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    # Standardize column names
    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    required_columns = [
        "links",
        "names",
        "ratings",
        "price for one",
        "cuisine",
        "images",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    # Clean text columns
    for col in ["names", "cuisine", "links", "images"]:
        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    df["names"] = df["names"].replace("", "Unknown")
    df["cuisine"] = df["cuisine"].replace("", "Unknown")

    # Convert ratings into numeric values
    df["rating_value"] = df["ratings"].apply(
        clean_number
    )

    # Convert prices into numeric values.
    # These values represent prices for two.
    df["price_value"] = df["price for one"].apply(
        clean_number
    )

    # Extract locality from available Zomato URLs
    df["location"] = df["links"].apply(
        extract_area
    )

    # Create text used for embedding generation
    def create_search_text(row):

        rating = (
            row["rating_value"]
            if pd.notna(row["rating_value"])
            else "Not available"
        )

        price = (
            row["price_value"]
            if pd.notna(row["price_value"])
            else "Not available"
        )

        return (
            f"Restaurant: {row['names']}. "
            f"Cuisine: {row['cuisine']}. "
            f"Rating: {rating}. "
            f"Price: {price} rupees for two. "
            f"Location: {row['location']}. "
            f"Kanpur restaurant."
        )

    df["search_text"] = df.apply(
        create_search_text,
        axis=1
    )

    print("\nData preprocessing completed.")
    print("Total records:", len(df))
    print("Available locations:",
          (df["location"] != "Not available").sum())
    print("Missing locations:",
          (df["location"] == "Not available").sum())

    return df
