from pathlib import Path

import polars as pl


def process_split(src: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Разбивает JSON на DataFrame пользователей и устройств."""
    src = Path(src)

    if not src.exists():
        raise FileNotFoundError("Файл не найден!")

    if src.suffix != ".json":
        raise ValueError(f"Файл в формате {src.suffix} не поддерживается")

    df = pl.read_json(src)

    def split(entity_type: str) -> pl.DataFrame:
        subset = df.filter(pl.col("type") == entity_type).drop("type")
        null_counts = subset.null_count().row(0)
        return subset.drop(
            [name for name, count in zip(subset.columns, null_counts) if count == subset.height]
        )

    return split("user"), split("device")
