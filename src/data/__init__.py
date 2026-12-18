"""Data pipeline: ABO download/parsing, splits, query construction, synthetic demo data."""

CATALOGUE_COLUMNS = [
    "product_id",
    "image_id",
    "image_path",  # relative to the data root
    "category",
    "color",
    "material",
    "style",
    "name",
    "split",
]
QUERY_COLUMNS = ["query_id", "product_id", "image_path", "source", "split", "category"]
