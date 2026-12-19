
import random
import pandas as pd
from pathlib import Path

# Existing dataset
CSV_PATH = Path("data/restaurant_data.csv")
TARGET_NEW_RECORDS = 200

# Keep the exact existing CSV columns
COLUMNS = [
    "links",
    "names",
    "ratings",
    "price for one",
    "cuisine",
    "images"
]

# Reproducible artificial data
rng = random.Random(42)

# Fictional restaurant name combinations
name_parts = [
    "Ganga", "Royal", "Urban", "Spice", "Nawab",
    "Heritage", "Tandoor", "Masala", "Golden", "Green",
    "Saffron", "Desi", "Riverside", "City", "Flavour",
    "Street", "Garden", "Classic", "Curry", "Food"
]

name_suffixes = [
    "Kitchen", "Cafe", "Bistro", "Restaurant", "Dhaba",
    "Grill", "Corner", "House", "Express", "Treats"
]

localities = [
    "Swaroop Nagar", "Mall Road", "Tilak Nagar",
    "Kakadeo", "Govind Nagar", "Kidwai Nagar",
    "Arya Nagar", "Shastri Nagar", "Kalyanpur",
    "Panki", "Lajpat Nagar", "Ashok Nagar",
    "Civil Lines", "Vijay Nagar", "Harsh Nagar",
    "Nawabganj", "Saket Nagar", "Fazalganj",
    "Rawatpur", "Barra"
]

cuisines = [
    "North Indian, Mughlai, Kebab",
    "South Indian, Dosa, Idli",
    "Chinese, Asian, Momos",
    "Italian, Pizza, Pasta",
    "Biryani, Hyderabadi, Kebab",
    "Fast Food, Burger, Sandwich",
    "Bakery, Desserts, Cakes, Coffee",
    "Street Food, Chaat, Snacks",
    "Punjabi, North Indian, Tandoori",
    "Cafe, Beverages, Desserts",
    "Mexican, Italian, Fast Food",
    "Thai, Asian, Chinese",
    "Indian, Thali, North Indian",
    "Rolls, Wraps, Fast Food",
    "Vegetarian, Jain, North Indian",
    "Seafood, Chinese, Continental",
    "Sweets, Mithai, Snacks",
    "Healthy Food, Salads, Juices",
    "BBQ, Grill, Kebab",
    "Ice Cream, Desserts, Beverages"
]

# Read existing CSV
if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH, encoding="utf-8")

if list(df.columns) != COLUMNS:
    raise ValueError(
        f"Unexpected CSV columns: {df.columns.tolist()}"
    )

existing_names = set(df["names"].dropna().astype(str))

new_records = []

# Generate 20 x 10 = 200 unique fictional names
for i, (part, suffix) in enumerate(
    ((p, s) for p in name_parts for s in name_suffixes),
    start=1
):
    name = f"Synthetic - {part} {suffix}"

    # Avoid duplicate names if script is run again
    if name in existing_names:
        continue

    price = rng.randrange(250, 3001, 50)
    rating = round(rng.uniform(3.2, 4.9), 1)

    new_records.append({
        "links": "",
        "names": name,
        "ratings": rating,
        "price for one": f"₹{price:,} for two",
        "cuisine": rng.choice(cuisines),
        "images": ""
    })

    if len(new_records) == TARGET_NEW_RECORDS:
        break

if len(new_records) < TARGET_NEW_RECORDS:
    raise ValueError("Could not generate 200 new unique records.")

# Append to the existing dataset
new_df = pd.DataFrame(new_records, columns=COLUMNS)
combined_df = pd.concat([df, new_df], ignore_index=True)

combined_df.to_csv(
    CSV_PATH,
    index=False,
    encoding="utf-8"
)

print("Synthetic data generation completed!")
print("Original records:", len(df))
print("New synthetic records:", len(new_df))
print("Total records:", len(combined_df))
print("CSV saved to:", CSV_PATH)
