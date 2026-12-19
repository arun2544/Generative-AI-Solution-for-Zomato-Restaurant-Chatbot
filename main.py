from src.data_loader import load_and_preprocess_data
from src.vector_db import RestaurantVectorDB
from src.config import (
    CSV_PATH,
    EMBEDDING_MODEL
)


def main():

    print(
        "Loading restaurant data..."
    )

    df = load_and_preprocess_data(
        CSV_PATH
    )

    print(
        f"Loaded {len(df)} restaurants."
    )

    vector_db = RestaurantVectorDB(
        EMBEDDING_MODEL
    )

    vector_db.build_from_dataframe(
        df
    )

    print(
        "Vector database created successfully."
    )


if __name__ == "__main__":

    main()