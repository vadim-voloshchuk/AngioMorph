Задание 3. Скользящее окно за 5 дней

Реализуйте функцию `rolling_5d_ekb(df: pl.DataFrame) -> pl.DataFrame`:

1. Отсортируйте данные по `["region", "date"]`.
2. Внутри каждого региона (`.over("region")`) рассчитайте:
   - скользящую сумму выручки за 5 дней (`roll5_sum`) через `rolling_sum(window_size=5, min_samples=1)`,
   - скользящую медиану выручки за 5 дней (`roll5_median`) через `rolling_median(window_size=5, min_samples=1)`.
3. Отфильтруйте регион `"Екатеринбург"` и верните первые **7** строк.