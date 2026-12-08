import pandas as pd
from pathlib import Path
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference

root = Path("benchmark_results")
output = root / "Results_Analysis.xlsx"

# Styling palette
navy_fill = PatternFill("solid", fgColor="17365D")
sub_navy_fill = PatternFill("solid", fgColor="2F5597")
zebra_fill = PatternFill("solid", fgColor="F8FAFC")
green_fill = PatternFill("solid", fgColor="D9EAD3")
yellow_fill = PatternFill("solid", fgColor="FFF2CC")
blue_fill = PatternFill("solid", fgColor="DDEBF7")
red_fill = PatternFill("solid", fgColor="FCE4D6")

white_bold = Font(color="FFFFFF", bold=True, size=11)
green_bold = Font(color="1E4620", bold=True)
yellow_bold = Font(color="7F6000", bold=True)
blue_bold = Font(color="17365D", bold=True)
red_bold = Font(color="833C0C", bold=True)
section_font = Font(bold=True, color="17365D", size=12)

thin_side = Side(style="thin", color="D9D9D9")
med_navy = Side(style="medium", color="17365D")
grid_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
header_border = Border(left=thin_side, right=thin_side, top=med_navy, bottom=med_navy)

metric_definitions = {
    "Dataset": "Benchmark dataset evaluated (PAMAP2 wearable inertial data or Intel Berkeley indoor mote telemetry).",
    "Sensor": "Sensor channel evaluated (PAMAP2: hand_acc_x, hand_gyro_x, hand_mag_x; Intel: temperature, humidity, light, voltage).",
    "Algorithm": "Edge downsampling method (uniform, std_dev, hp_pe, hp_energy, hybrid, spaced_hybrid).",
    "Mode": "Retention control strategy: PID adapts budget to queue occupancy; Fixed uses a constant matched budget.",
    "Reduction (%)": "Target percentage of original samples discarded before transmission.",
    "Retained (%)": "Percentage of original samples kept and transmitted (100% - Reduction %).",
    "RMSE": "Root Mean Square Error between original and reconstructed signal (in sensor units). Lower is better.",
    "MAE": "Mean Absolute Error between original and reconstructed signal. Lower is better.",
    "PRDN (%)": "Percentage Root-mean-square Difference Normalised by signal energy. Lower is better (Winner = Green).",
    "Event Retention (%)": "Percentage of significant signal changes (95th percentile spikes/transitions) preserved. Higher is better (Winner = Yellow).",
    "Runtime (ms)": "Mean per-window edge selection execution time in milliseconds. Lower is better.",
    "Queue Drops": "Total samples dropped when the 240-sample network buffer overflows during congestion. Lower is better.",
    "Mean Queue (%)": "Average buffer occupancy across the 22-window nominal/congestion/recovery traffic profile.",
    "Good Trade-off?": "Pareto-optimal flag ('Yes' = Blue): no other algorithm achieves both lower PRDN (%) and higher Event Retention (%).",
    "Best Reconstruction": "Winning algorithm achieving the lowest reconstruction error (PRDN %) in the group.",
    "Lowest PRDN (%)": "Lowest (best) normalised reconstruction error achieved within the group.",
    "Best Event Retention": "Winning algorithm preserving the highest share of P95 signal changes in the group.",
    "Highest Events (%)": "Highest (best) P95 event retention percentage achieved within the group."
}


def find_first_existing(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None


def add_pareto(df, groups):
    df = df.copy()
    df["Good Trade-off?"] = "No"
    for _, group in df.groupby(groups):
        for i, row in group.iterrows():
            dominated = (
                (group["PRDN (%)"] <= row["PRDN (%)"]) &
                (group["Event Retention (%)"] >= row["Event Retention (%)"]) &
                (
                    (group["PRDN (%)"] < row["PRDN (%)"]) |
                    (group["Event Retention (%)"] > row["Event Retention (%)"])
                )
            ).any()
            if not dominated:
                df.loc[i, "Good Trade-off?"] = "Yes"
    return df


def find_winners(df, groups):
    rows = []
    for key, group in df.groupby(groups):
        quality = group.loc[group["PRDN (%)"].idxmin()]
        events = group.loc[group["Event Retention (%)"].idxmax()]
        if not isinstance(key, tuple):
            key = (key,)
        rows.append([
            *key,
            quality["Algorithm"], quality["PRDN (%)"],
            events["Algorithm"], events["Event Retention (%)"]
        ])
    return pd.DataFrame(rows, columns=[
        *groups, "Best Reconstruction", "Lowest PRDN (%)",
        "Best Event Retention", "Highest Events (%)"
    ])


def load_dataset_tables(dataset_name, base_dir):
    summary_path = find_first_existing([
        base_dir / "full_dataset/benchmark_summary.csv",
        base_dir / "benchmark_summary.csv"
    ])
    pid_path = find_first_existing([
        base_dir / "pid_comparison.csv"
    ])
    delivery_path = find_first_existing([
        base_dir / "delivery_comparison.csv"
    ])

    tables = {}

    if summary_path:
        baseline = pd.read_csv(summary_path)
        opt_cols = ["MAE_mean", "selection_time_ms_mean"]
        keep_cols = ["sensor_type", "algorithm", "target_reduction_pct", "RMSE_mean", "PRDN_pct_mean", "P95_retained_pct_mean"]
        for oc in opt_cols:
            if oc in baseline.columns:
                keep_cols.append(oc)

        base = baseline[keep_cols].copy()
        rename_map = {
            "sensor_type": "Sensor",
            "algorithm": "Algorithm",
            "target_reduction_pct": "Reduction (%)",
            "RMSE_mean": "RMSE",
            "MAE_mean": "MAE",
            "PRDN_pct_mean": "PRDN (%)",
            "P95_retained_pct_mean": "Event Retention (%)",
            "selection_time_ms_mean": "Runtime (ms)"
        }
        base = base.rename(columns=rename_map)
        base.insert(0, "Dataset", dataset_name)
        base.insert(3, "Retained (%)", 100 - base["Reduction (%)"])
        base = base.sort_values(["Sensor", "Reduction (%)", "Algorithm"]).reset_index(drop=True)
        base = add_pareto(base, ["Sensor", "Reduction (%)"])
        tables["base"] = base
        tables["winners"] = find_winners(base, ["Sensor", "Reduction (%)"])

        averages = base.groupby(["Sensor", "Algorithm"], as_index=False)[["PRDN (%)", "Event Retention (%)"]].mean()
        tables["overall"] = find_winners(averages, ["Sensor"])
    else:
        print(f"[{dataset_name}] Missing benchmark_summary.csv under {base_dir}")

    if pid_path and delivery_path:
        pid = pd.read_csv(pid_path)
        delivery = pd.read_csv(delivery_path)
        compare = pid.merge(
            delivery,
            on=["Sensor", "Algorithm", "Mode", "Drops"],
            validate="one_to_one"
        )
        comp_cols = ["Sensor", "Algorithm", "Mode", "Retained %", "PRDN After", "RMSE After", "Events After", "Drops"]
        if "Mean queue %" in compare.columns:
            comp_cols.append("Mean queue %")

        compare = compare[comp_cols].rename(columns={
            "Retained %": "Retained (%)",
            "PRDN After": "PRDN (%)",
            "RMSE After": "RMSE",
            "Events After": "Event Retention (%)",
            "Drops": "Queue Drops",
            "Mean queue %": "Mean Queue (%)"
        })
        compare.insert(0, "Dataset", dataset_name)
        compare = compare.sort_values(["Sensor", "Mode", "Algorithm"]).reset_index(drop=True)
        compare = add_pareto(compare, ["Sensor", "Mode"])
        tables["compare"] = compare
        tables["pid_winners"] = find_winners(compare, ["Sensor", "Mode"])
    else:
        print(f"[{dataset_name}] Missing pid_comparison.csv or delivery_comparison.csv under {base_dir}")

    return tables


datasets = {
    "PAMAP2": load_dataset_tables("PAMAP2", root / "pamap2"),
    "Intel": load_dataset_tables("Intel Berkeley", root / "intel")
}

sheets = {}
for ds_prefix, t in datasets.items():
    tag = "PAMAP2" if ds_prefix == "PAMAP2" else "Intel"
    if "base" in t:
        sheets[f"{tag} Baseline"] = t["base"]
    if "winners" in t:
        sheets[f"{tag} Winners"] = t["winners"]
    if "overall" in t:
        sheets[f"{tag} Overall"] = t["overall"]
    if "compare" in t:
        sheets[f"{tag} PID vs Fixed"] = t["compare"]
    if "pid_winners" in t:
        sheets[f"{tag} PID Winners"] = t["pid_winners"]

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    for name, df in sheets.items():
        df_out = df.copy()
        for col_name in df_out.select_dtypes(include="float").columns:
            decimals = 4 if col_name in ["RMSE", "MAE"] else 2
            df_out[col_name] = df_out[col_name].round(decimals)

        df_out.to_excel(writer, sheet_name=name[:31], index=False)
        ws = writer.sheets[name[:31]]

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 26

        for cell in ws[1]:
            cell.fill = navy_fill
            cell.font = white_bold
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = header_border

        headers = list(df_out.columns)

        for r_idx in range(2, ws.max_row + 1):
            ws.row_dimensions[r_idx].height = 20
            row_fill = zebra_fill if r_idx % 2 == 0 else PatternFill(fill_type=None)

            for c_idx, col_name in enumerate(headers, start=1):
                cell = ws.cell(r_idx, c_idx)
                if row_fill.fill_type:
                    cell.fill = row_fill
                cell.border = grid_border

                if col_name in ["Dataset", "Sensor", "Algorithm", "Mode", "Best Reconstruction", "Best Event Retention"]:
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                    if col_name in ["Algorithm", "Mode"]:
                        cell.font = Font(bold=True)
                elif col_name == "Good Trade-off?":
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                    if col_name in ["RMSE", "MAE"]:
                        cell.number_format = "0.0000"
                    elif col_name == "Queue Drops":
                        cell.number_format = "#,##0"
                    elif isinstance(cell.value, (int, float)):
                        cell.number_format = "0.00"

        if name.endswith("Baseline") or name.endswith("PID vs Fixed"):
            groups = ["Sensor", "Reduction (%)"] if name.endswith("Baseline") else ["Sensor", "Mode"]
            prdn_col = headers.index("PRDN (%)") + 1
            rmse_col = headers.index("RMSE") + 1
            event_col = headers.index("Event Retention (%)") + 1
            pareto_col = headers.index("Good Trade-off?") + 1
            drops_col = headers.index("Queue Drops") + 1 if "Queue Drops" in headers else None

            for _, group in df_out.groupby(groups):
                best_prdn = group["PRDN (%)"].min()
                worst_prdn = group["PRDN (%)"].max()
                best_rmse = group["RMSE"].min()
                best_events = group["Event Retention (%)"].max()
                worst_events = group["Event Retention (%)"].min()

                for index, item in group.iterrows():
                    row = index + 2
                    if item["PRDN (%)"] == best_prdn:
                        ws.cell(row, prdn_col).fill = green_fill
                        ws.cell(row, prdn_col).font = green_bold
                    elif item["PRDN (%)"] == worst_prdn:
                        ws.cell(row, prdn_col).fill = red_fill
                        ws.cell(row, prdn_col).font = red_bold

                    if item["RMSE"] == best_rmse:
                        ws.cell(row, rmse_col).fill = green_fill
                        ws.cell(row, rmse_col).font = green_bold

                    if item["Event Retention (%)"] == best_events:
                        ws.cell(row, event_col).fill = yellow_fill
                        ws.cell(row, event_col).font = yellow_bold
                    elif item["Event Retention (%)"] == worst_events:
                        ws.cell(row, event_col).fill = red_fill
                        ws.cell(row, event_col).font = red_bold

                    if item["Good Trade-off?"] == "Yes":
                        ws.cell(row, pareto_col).fill = blue_fill
                        ws.cell(row, pareto_col).font = blue_bold

            if drops_col is not None:
                for _, s_group in df_out.groupby("Sensor"):
                    min_drops = s_group["Queue Drops"].min()
                    max_drops = s_group["Queue Drops"].max()
                    for index, item in s_group.iterrows():
                        row = index + 2
                        if item["Queue Drops"] == min_drops:
                            ws.cell(row, drops_col).fill = green_fill
                            ws.cell(row, drops_col).font = green_bold
                        elif item["Queue Drops"] == max_drops:
                            ws.cell(row, drops_col).fill = red_fill
                            ws.cell(row, drops_col).font = red_bold

        if name.endswith("Winners") or name.endswith("Overall"):
            for row in range(2, ws.max_row + 1):
                for heading, fill_style, font_style in [
                    ("Best Reconstruction", green_fill, green_bold),
                    ("Lowest PRDN (%)", green_fill, green_bold),
                    ("Best Event Retention", yellow_fill, yellow_bold),
                    ("Highest Events (%)", yellow_fill, yellow_bold)
                ]:
                    col = headers.index(heading) + 1
                    ws.cell(row, col).fill = fill_style
                    ws.cell(row, col).font = font_style

        for col in ws.columns:
            letter = get_column_letter(col[0].column)
            width = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[letter].width = max(width + 4, 14)

        last_row = ws.max_row
        row = last_row + 3
        max_col = max(len(headers), 4)

        ws.cell(row, 1, "COLOUR LEGEND & WINNER / TRADE-OFF RULES").font = section_font
        row += 1
        ws.cell(row, 1, "Highlight / Tag").fill = sub_navy_fill
        ws.cell(row, 1).font = white_bold
        ws.cell(row, 1).border = grid_border
        ws.cell(row, 2, "Meaning & Decision Criterion").fill = sub_navy_fill
        ws.cell(row, 2).font = white_bold
        ws.cell(row, 2).border = grid_border
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
        ws.row_dimensions[row].height = 22

        legend = [
            ("Green (Winner - Fidelity)", green_fill, green_bold, "Best reconstruction accuracy (lowest PRDN % / RMSE) or lowest Queue Drops in group."),
            ("Yellow (Winner - Events)", yellow_fill, yellow_bold, "Best significant-change preservation (highest P95 Event Retention %) in group."),
            ("Blue (Pareto Trade-off)", blue_fill, blue_bold, "Good Trade-off ('Yes'): non-dominated balance between reconstruction fidelity and event retention."),
            ("Rose (Trade-off Warning)", red_fill, red_bold, "Highest error or highest packet drop count in the comparison group.")
        ]

        for label, fill_style, font_style, meaning in legend:
            row += 1
            c1 = ws.cell(row, 1, label)
            c1.fill = fill_style
            c1.font = font_style
            c1.border = grid_border
            c1.alignment = Alignment(vertical="center")

            c2 = ws.cell(row, 2, meaning)
            c2.border = grid_border
            c2.alignment = Alignment(wrap_text=True, vertical="center")
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
            for mc in range(3, max_col + 1):
                ws.cell(row, mc).border = grid_border
            ws.row_dimensions[row].height = 22

        row += 2
        ws.cell(row, 1, "METRIC DEFINITIONS (THIS SHEET)").font = section_font
        row += 1
        ws.cell(row, 1, "Column / Metric").fill = sub_navy_fill
        ws.cell(row, 1).font = white_bold
        ws.cell(row, 1).border = grid_border
        ws.cell(row, 2, "Definition & Interpretation").fill = sub_navy_fill
        ws.cell(row, 2).font = white_bold
        ws.cell(row, 2).border = grid_border
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
        ws.row_dimensions[row].height = 22

        for heading in headers:
            if heading in metric_definitions:
                row += 1
                m1 = ws.cell(row, 1, heading)
                m1.font = Font(bold=True, color="17365D")
                m1.fill = zebra_fill
                m1.border = grid_border
                m1.alignment = Alignment(vertical="center")

                m2 = ws.cell(row, 2, metric_definitions[heading])
                m2.border = grid_border
                m2.alignment = Alignment(wrap_text=True, vertical="center")
                ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
                for mc in range(3, max_col + 1):
                    ws.cell(row, mc).border = grid_border
                ws.row_dimensions[row].height = 24

        ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 18, 26)
        print(f"Added: {name} ({len(df_out)} rows)")

    # Graphs sheet across PAMAP2 and Intel Berkeley
    ws = writer.book.create_sheet("Graphs")
    ws["A1"] = "Signal Quality vs Data Reduction (PAMAP2 & Intel Berkeley)"
    ws["A1"].font = Font(bold=True, size=14, color="17365D")
    ws["A2"] = "Lower PRDN (%) means better signal reconstruction."

    start = 4
    colors = {
        "uniform": "2563EB",
        "std_dev": "EA580C",
        "hp_pe": "9333EA",
        "hp_energy": "DC2626",
        "hybrid": "16A34A",
        "spaced_hybrid": "0891B2"
    }

    for ds_prefix, t in datasets.items():
        if "base" not in t:
            continue
        tag = "PAMAP2" if ds_prefix == "PAMAP2" else "Intel Berkeley"
        for sensor, group in t["base"].groupby("Sensor"):
            pivot = group.pivot_table(
                index="Reduction (%)",
                columns="Algorithm",
                values="PRDN (%)"
            ).sort_index()

            data_col = 12
            ws.cell(start, data_col, "Reduction (%)").font = Font(bold=True)
            for j, algorithm in enumerate(pivot.columns, data_col + 1):
                ws.cell(start, j, algorithm).font = Font(bold=True)

            for i, (reduction, values) in enumerate(pivot.iterrows(), start + 1):
                ws.cell(i, data_col, reduction)
                for j, value in enumerate(values, data_col + 1):
                    c = ws.cell(i, j, float(value))
                    c.number_format = "0.00"

            chart = LineChart()
            chart.title = f"{tag} - {sensor}: PRDN vs Data Reduction"
            chart.y_axis.title = "PRDN (%) - Lower is better"
            chart.x_axis.title = "Data Reduction (%)"
            chart.width = 20
            chart.height = 10
            chart.style = 13

            data = Reference(
                ws, min_col=data_col + 1,
                max_col=data_col + len(pivot.columns),
                min_row=start, max_row=start + len(pivot)
            )
            categories = Reference(
                ws, min_col=data_col,
                min_row=start + 1,
                max_row=start + len(pivot)
            )

            chart.add_data(data, titles_from_data=True)
            chart.set_categories(categories)

            for series, algorithm in zip(chart.series, pivot.columns):
                series.graphicalProperties.line.solidFill = colors.get(algorithm, "64748B")
                series.graphicalProperties.line.width = 30000

            ws.add_chart(chart, f"A{start}")
            start += 22

    ws.column_dimensions["A"].width = 25
    print("Added: Graphs")

print(f"\nExcel report created: {output}")