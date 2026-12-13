Задание 2. Отклонение от среднего по региону через `.over()`

Реализуйте функцию `top3_diff_from_mean(df: pl.DataFrame) -> pl.DataFrame`:

1. С помощью `.over("region")` добавьте столбец `diff_from_mean = revenue - pl.col("revenue").mean().over("region")`.
2. Найдите и верните по **3 дня с самым большим положительным отклонением** в каждом регионе.