from statistics import median

from .io import write_csv

SLICE_NAMES = {"all": "Все", "far": "Дальние", "near": "Ближние", "rain": "Дождь", "dry": "Сухо"}


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def quality_table(models):
    return table(
        ["Модель", "Срез", "n", "MAE, ч", "Недооценки, n", "Недооценка на заказ, ч",
         "Покрытие", "Ширина, ч"],
        [(model, SLICE_NAMES[name], row["n"], f"{row['mae_hours']:.3f}", row["underestimated_count"],
          f"{row['mean_underestimate_hours']:.3f}", f"{row['interval_coverage']:.1%}",
          f"{row['interval_width_hours']:.3f}")
         for model, sections in models.items() for name, row in sections.items() if row is not None],
    )


def benchmark_table(versions):
    return table(
        ["Версия", "Повтор", "Запросы", "RPS", "Ошибки", "HTTP p50, мс", "HTTP p95, мс",
         "Сервис p50, мс", "Сервис p95, мс", "Слоты p95, мс"],
        [(name, row["trial"], row["requests"], f"{row['completed_rps']:.2f}", row["errors"],
          *("—" if row[key] is None else f"{row[key]:.3f}" for key in
            ("http_ms_p50", "http_ms_p95", "service_ms_p50", "service_ms_p95", "slot_to_end_ms_p95")))
         for name, trials in versions.items() for row in trials],
    )


def write_summary(report_dir, offline, speed, replay, refresh_report):
    bootstrap = offline["bootstrap"]
    data_table = table(
        ["Часть", "Начало UTC", "Конец UTC", "Готовность на UTC", "Всего", "Незрелые", "Готовые", "Клиенты"],
        [(name, row["begin_utc_inclusive"], row["end_utc_exclusive"], row["label_freeze_utc"],
          row["total"], row["immature"], row["usable"], row["customer_groups"])
         for name, row in {**offline["periods"], **refresh_report["periods"]}.items()],
    )
    selection_table = table(
        ["Ступень", "n", "MAE, ч"],
        [(name, row["n"], f"{row['mae_hours']:.3f}") for name, row in offline["selection"].items()],
    )
    resources = table(
        ["Формат", "JSON, байт", "Комплект JSON, байт", "Память модели, байт",
         "Пик загрузки модели, байт", "Медиана среднего вызова модели, нс"],
        [(version, values["artifact_bytes"], values["bundle_bytes"], values["resident_bytes"],
          values["peak_bytes"], f"{median(row['mean_ns_per_call'] for row in values['model_trials']):.0f}")
         for version, values in speed["resources"].items()],
    )
    timeline = table(
        ["UTC", "Событие", "Причина или наблюдения", "Активная версия"],
        [(row["utc"], row["action"], row.get("reason", row.get("observations", "—")), row["active"])
         for row in replay["journal"] if row["action"] != "guard_window"],
    )
    cohorts = table(
        ["Начало UTC", "Конец UTC", "На момент UTC", "Когорта закрыта", "Заказов",
         "Готовых меток", "Готовность", "Посчитано прогнозов", "MAE по версиям, ч"],
        [(row["begin_utc_inclusive"], row["end_utc_exclusive"], row["as_of_utc"],
          "да" if row["closed"] else "нет", row["orders"], row["ready_labels"],
          f"{row['ready_fraction']:.1%}", row["scored_predictions"],
          ", ".join(f"{key} = {value['mae_hours']:.3f}" for key, value in row["quality_by_version"].items()) or "—")
         for row in replay["cohorts"]],
    )
    guard = table(
        ["Проверка", "Результат"],
        [(name, "прошла" if passed else "сработал запрет")
         for name, passed in refresh_report["quality_and_service_checks"].items()],
    )
    parts = [
        "# Отчёт полного эксперимента",
        "Учебная симуляция. Округление используется только в таблицах. Счётчики и сырые замеры "
        "лежат в файлах рядом с отчётом.",
        "## Границы выборок", data_table,
        "## Лестница на валидации", selection_table, f"Выбрана модель **{offline['selected']}**.",
        "## Закрытый тест", quality_table(offline["test"]),
        f"Выигрыш в MAE {bootstrap['gain_hours']:.3f} ч. Парный 95% ДИ "
        f"[{bootstrap['ci95_low_hours']:.3f}; {bootstrap['ci95_high_hours']:.3f}] ч, "
        f"{bootstrap['n_blocks']} суточных блоков и {bootstrap['repetitions']} повторов.",
        "## Нагрузочный тест до и после оптимизации",
        f"Стенд — {speed['host']['os']}, {speed['host']['processor']}, "
        f"{speed['host']['logical_cpus']} логических CPU, Python {speed['host']['python']}.",
        benchmark_table(speed["latency"]), resources,
        f"Максимальная разница прогнозов на закрытом тесте — {speed['max_prediction_difference_hours']:.3g} ч. "
        f"Основной комплект после проверки — **{speed['selected_bundle']}**.",
        "## Воспроизведение выпуска и инцидента", timeline,
        f"Режим в конце потока — {replay['state_at_end']}. Активна версия **{replay['active_at_end']}**.",
        "## Готовность фактов доставки", cohorts,
        "## Цикл переобучения", quality_table(refresh_report["gate_metrics"]),
        benchmark_table(refresh_report["latency"]), guard,
        f"Решение **{refresh_report['decision']}**. Текущая версия **{refresh_report['serving_after_gate']}**.",
    ]
    (report_dir / "report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def write_test_predictions(report_dir, offline, examples, baseline, candidate):
    rows = []
    for model, predictor in (("median", baseline), (offline["selected"], candidate)):
        for row in examples:
            estimate = predictor.predict(row.features)
            lower, upper = predictor.band(estimate)
            rows.append({"model": model, "order_id": row.order_id, "customer_id": row.customer_id,
                         "decision_at": row.decision_at, **row.features, "actual_hours": row.actual,
                         "estimate_hours": estimate, "lower_hours": lower, "upper_hours": upper})
    write_csv(report_dir / "test_predictions.csv", rows)
