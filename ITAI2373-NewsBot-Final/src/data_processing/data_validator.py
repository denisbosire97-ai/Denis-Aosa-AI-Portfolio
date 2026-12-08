"""Schema, missingness, and class-balance validator for news corpora."""
import pandas as pd


class DataValidator:
    """Validates NewsBot 2.0 DataFrames prior to training or batch inference."""

    REQUIRED_COLUMNS = ("article_id", "title", "content", "category", "date", "source")

    @classmethod
    def validate(cls, df: pd.DataFrame) -> dict:
        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        null_total = int(df[list(cls.REQUIRED_COLUMNS)].isnull().sum().sum())
        return {
            "row_count": int(len(df)),
            "null_values": null_total,
            "categories": df["category"].value_counts().to_dict(),
            "is_valid": len(df) > 0 and null_total == 0,
        }
