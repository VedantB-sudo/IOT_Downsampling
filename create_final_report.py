import pandas as pd
from pathlib import Path
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

folder = Path("benchmark_results")

sources = {
    "PAMAP2 Baseline": [
        folder / "pamap2/full_dataset/benchmark_summary.csv",
        folder / "pamap2/benchmark_summary.csv"
    ],
    "PAMAP2 PID": [folder / "pamap2/pid_comparison.csv"],
    "PAMAP2 Delivery": [folder / "pamap2/delivery_comparison.csv"],
    "Intel Baseline": [
        folder / "intel/full_dataset/benchmark_summary.csv",
        folder / "intel/benchmark_summary.csv"
    ],
    "Intel PID": [folder / "intel/pid_comparison.csv"],
    "Intel Delivery": [folder / "intel/delivery_comparison.csv"]
}

baseline_cols = {
    "Algorithm": "algorithm",
    "Sensor / Signal": "sensor_type",
    "Data Reduction (%)": "target_reduction_pct",
    "PRDN (%)": "PRDN_pct_mean",
    "RMSE": "RMSE_mean",
    "MAE": "MAE_mean",
    "Event Retention (%)": "P95_retained_pct_mean",
    "Processing Time (ms)": "selection_time_ms_mean",
    "Windows Tested": "window_count"
}

pid_cols = {
    "Sensor / Signal": "Sensor",
    "Algorithm": "Algorithm",
    "Mode": "Mode",
    "Average Retained (%)": "Retained %",
    "RMSE": "RMSE",
    "PRDN (%)": "PRDN %",
    "Event Retention (%)": "P95 event %",
    "Queue Drops": "Drops",
    "Mean Queue (%)": "Mean queue %"
}

delivery_cols = {
    "Sensor / Signal": "Sensor",
    "Algorithm": "Algorithm",
    "Mode": "Mode",
    "RMSE Before": "RMSE Before",
    "RMSE After": "RMSE After",
    "PRDN Before (%)": "PRDN Before",
    "PRDN After (%)": "PRDN After",
    "Events Before (%)": "Events Before",
    "Events After (%)": "Events After",
    "Queue Drops": "Drops"
}

metrics = {
    "Algorithm": "Edge downsampling method evaluated on the sensor stream.",
    "Sensor / Signal": "Sensor channel evaluated (PAMAP2 inertial axes or Intel Berkeley environmental/voltage sensors).",
    "Data Retained (%)": "Percentage of original readings kept and transmitted (100% - Data Reduction %).",
    "Data Reduction (%)": "Target percentage of original readings removed before transmission.",
    "Average Retained (%)": "Mean percentage of samples retained across all 22 traffic windows.",
    "RMSE": "Root Mean Square Error between original and reconstructed signal. Lower is better (Winner = Green).",
    "MAE": "Mean Absolute Error between original and reconstructed signal. Lower is better (Winner = Green).",
    "PRDN (%)": "Percentage Root-mean-square Difference Normalised by signal energy. Lower is better (Winner = Green).",
    "Event Retention (%)": "Percentage of large signal transitions (P95 spikes) retained. Higher is better (Winner = Yellow).",
    "Processing Time (ms)": "Average edge selection runtime per 1,000-sample window in milliseconds. Lower is better.",
    "Windows Tested": "Total number of segmented evaluation windows processed.",
    "Mean Queue (%)": "Average network buffer occupancy across nominal, congestion, and recovery windows.",
    "Queue Drops": "Total samples discarded when the 240-sample buffer becomes full. Lower is better (Winner = Green).",
    "Mode": "Retention controller mode: PID adapts rate dynamically; Fixed uses a constant matched rate.",
    "Pareto Trade-off": "Non-dominated status ('Winner Trade-off' = Blue): no other algorithm beats it on both PRDN and Event Retention."
}

algorithms = {
    "uniform": "Uniform Decimation: selects readings at fixed, regular intervals.",
    "std_dev": "Standard Deviation: prioritises windows/regions with high local amplitude variance.",
    "hp_pe": "High-Pass Permutation Entropy: selects points based on ordinal pattern complexity changes.",
    "hp_energy": "High-Pass Energy: prioritises high-frequency transient energy bursts.",
    "hybrid": "Hybrid (HP-PE + HP-Energy): equally weighted combination of signal complexity and high-frequency energy.",
    "spaced_hybrid": "Spaced Hybrid: combines Hybrid importance scoring with a minimum spacing constraint."
}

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


def add_pareto_column(df, group_cols, prdn_col, event_col):
    df = df.copy()
    df["Pareto Trade-off"] = "Dominated"
    for _, grp in df.groupby(group_cols):
        for idx, row in grp.iterrows():
            dominated = (
                (grp[prdn_col] <= row[prdn_col]) &
                (grp[event_col] >= row[event_col]) &
                ((grp[prdn_col] < row[prdn_col]) | (grp[event_col] > row[event_col]))
            ).any()
            if not dominated:
                df.loc[idx, "Pareto Trade-off"] = "Winner Trade-off"
    return df


def resolve_path(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None


def schema_for_sheet(sheet_name):
    if sheet_name.endswith("Baseline"):
        return baseline_cols
    if sheet_name.endswith("PID"):
        return pid_cols
    return delivery_cols


output = folder / "Dissertation_Results.xlsx"

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    for name, candidates in sources.items():
        path = resolve_path(candidates)
        if not path:
            print(f"Missing: {candidates[0]}")
            continue

        col_map = schema_for_sheet(name)
        df = pd.read_csv(path)
        available_map = {k: v for k, v in col_map.items() if v in df.columns}
        missing = [k for k in col_map if k not in available_map]
        if missing:
            print(f"[{name}] Skipping missing columns: {missing}")

        result = df[list(available_map.values())].copy()
        result.columns = list(available_map.keys())

        if name.endswith("Baseline") and "Data Reduction (%)" in result.columns:
            insert_at = list(result.columns).index("Data Reduction (%)") + 1
            result.insert(insert_at, "Data Retained (%)", 100 - result["Data Reduction (%)"])
            if "PRDN (%)" in result.columns and "Event Retention (%)" in result.columns:
                result = add_pareto_column(
                    result, ["Sensor / Signal", "Data Reduction (%)"], "PRDN (%)", "Event Retention (%)"
                )
        elif name.endswith("PID") and {"PRDN (%)", "Event Retention (%)"}.issubset(result.columns):
            result = add_pareto_column(
                result, ["Sensor / Signal", "Mode"], "PRDN (%)", "Event Retention (%)"
            )
        elif name.endswith("Delivery") and {"PRDN After (%)", "Events After (%)"}.issubset(result.columns):
            result = add_pareto_column(
                result, ["Sensor / Signal", "Mode"], "PRDN After (%)", "Events After (%)"
            )

        for col_name in result.select_dtypes(include="float").columns:
            decimals = 4 if "RMSE" in col_name or "MAE" in col_name else 2
            result[col_name] = result[col_name].round(decimals)

        sheet_title = name[:31]
        result.to_excel(writer, sheet_name=sheet_title, index=False)

        ws = writer.sheets[sheet_title]
        ws.freeze_panes = "A2"
        last_row = ws.max_row
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 26

        for cell in ws[1]:
            cell.fill = navy_fill
            cell.font = white_bold
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = header_border

        headers = list(result.columns)

        for r_idx in range(2, last_row + 1):
            ws.row_dimensions[r_idx].height = 20
            row_fill = zebra_fill if r_idx % 2 == 0 else PatternFill(fill_type=None)

            for c_idx, col_name in enumerate(headers, start=1):
                cell = ws.cell(r_idx, c_idx)
                if row_fill.fill_type:
                    cell.fill = row_fill
                cell.border = grid_border

                if col_name in ["Algorithm", "Sensor / Signal", "Mode"]:
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                    if col_name in ["Algorithm", "Mode"]:
                        cell.font = Font(bold=True)
                elif col_name == "Pareto Trade-off":
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                    if cell.value == "Winner Trade-off":
                        cell.fill = blue_fill
                        cell.font = blue_bold
                else:
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                    if "RMSE" in col_name or "MAE" in col_name:
                        cell.number_format = "0.0000"
                    elif col_name in ["Queue Drops", "Windows Tested"]:
                        cell.number_format = "#,##0"
                    elif isinstance(cell.value, (int, float)):
                        cell.number_format = "0.00"

        if name.endswith("Baseline"):
            group_cols = ["Sensor / Signal", "Data Reduction (%)"]
            prdn_col, rmse_col, mae_col, ev_col = "PRDN (%)", "RMSE", "MAE", "Event Retention (%)"
        elif name.endswith("PID"):
            group_cols = ["Sensor / Signal", "Mode"]
            prdn_col, rmse_col, mae_col, ev_col = "PRDN (%)", "RMSE", None, "Event Retention (%)"
        else:
            group_cols = ["Sensor / Signal", "Mode"]
            prdn_col, rmse_col, mae_col, ev_col = "PRDN After (%)", "RMSE After", None, "Events After (%)"

        if all(c in headers for c in group_cols + [prdn_col, rmse_col, ev_col]):
            for _, grp in result.groupby(group_cols):
                best_prdn, worst_prdn = grp[prdn_col].min(), grp[prdn_col].max()
                best_rmse = grp[rmse_col].min()
                best_mae = grp[mae_col].min() if mae_col and mae_col in grp.columns else None
                best_ev, worst_ev = grp[ev_col].max(), grp[ev_col].min()

                for idx, item in grp.iterrows():
                    r = idx + 2
                    if item[prdn_col] == best_prdn:
                        ws.cell(r, headers.index(prdn_col) + 1).fill = green_fill
                        ws.cell(r, headers.index(prdn_col) + 1).font = green_bold
                    elif item[prdn_col] == worst_prdn:
                        ws.cell(r, headers.index(prdn_col) + 1).fill = red_fill
                        ws.cell(r, headers.index(prdn_col) + 1).font = red_bold

                    if item[rmse_col] == best_rmse:
                        ws.cell(r, headers.index(rmse_col) + 1).fill = green_fill
                        ws.cell(r, headers.index(rmse_col) + 1).font = green_bold

                    if best_mae is not None and item[mae_col] == best_mae:
                        ws.cell(r, headers.index(mae_col) + 1).fill = green_fill
                        ws.cell(r, headers.index(mae_col) + 1).font = green_bold

                    if item[ev_col] == best_ev:
                        ws.cell(r, headers.index(ev_col) + 1).fill = yellow_fill
                        ws.cell(r, headers.index(ev_col) + 1).font = yellow_bold
                    elif item[ev_col] == worst_ev:
                        ws.cell(r, headers.index(ev_col) + 1).fill = red_fill
                        ws.cell(r, headers.index(ev_col) + 1).font = red_bold

        if "Queue Drops" in headers and "Sensor / Signal" in headers:
            drops_idx = headers.index("Queue Drops") + 1
            for _, s_grp in result.groupby("Sensor / Signal"):
                min_d, max_d = s_grp["Queue Drops"].min(), s_grp["Queue Drops"].max()
                for idx, item in s_grp.iterrows():
                    r = idx + 2
                    if item["Queue Drops"] == min_d:
                        ws.cell(r, drops_idx).fill = green_fill
                        ws.cell(r, drops_idx).font = green_bold
                    elif item["Queue Drops"] == max_d:
                        ws.cell(r, drops_idx).fill = red_fill
                        ws.cell(r, drops_idx).font = red_bold

        for col in ws.columns:
            letter = get_column_letter(col[0].column)
            width = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[letter].width = max(width + 4, 15)

        max_col = max(len(headers), 4)
        row = last_row + 3

        ws.cell(row, 1, "COLOUR LEGEND & WINNER / TRADE-OFF GUIDE").font = section_font
        row += 1
        ws.cell(row, 1, "Colour / Status").fill = sub_navy_fill
        ws.cell(row, 1).font = white_bold
        ws.cell(row, 1).border = grid_border
        ws.cell(row, 2, "Interpretation").fill = sub_navy_fill
        ws.cell(row, 2).font = white_bold
        ws.cell(row, 2).border = grid_border
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
        ws.row_dimensions[row].height = 22

        legend_items = [
            ("Green (Winner - Accuracy / Drops)", green_fill, green_bold, "Best (lowest) reconstruction error (PRDN %, RMSE, MAE) or lowest Queue Drops in the comparison group."),
            ("Yellow (Winner - Events)", yellow_fill, yellow_bold, "Best (highest) P95 significant-event retention in the comparison group."),
            ("Blue (Winner Trade-off)", blue_fill, blue_bold, "Pareto-optimal balance: no other algorithm outperforms it on both reconstruction accuracy and event retention."),
            ("Rose (Trade-off Cost)", red_fill, red_bold, "Highest error or highest queue packet loss in the comparison group.")
        ]

        for label, f_fill, f_font, desc in legend_items:
            row += 1
            c1 = ws.cell(row, 1, label)
            c1.fill = f_fill
            c1.font = f_font
            c1.border = grid_border
            c1.alignment = Alignment(vertical="center")

            c2 = ws.cell(row, 2, desc)
            c2.border = grid_border
            c2.alignment = Alignment(wrap_text=True, vertical="center")
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
            for mc in range(3, max_col + 1):
                ws.cell(row, mc).border = grid_border
            ws.row_dimensions[row].height = 22

        row += 2
        ws.cell(row, 1, "METRIC EXPLANATIONS (THIS SHEET)").font = section_font
        row += 1
        ws.cell(row, 1, "Metric / Column").fill = sub_navy_fill
        ws.cell(row, 1).font = white_bold
        ws.cell(row, 1).border = grid_border
        ws.cell(row, 2, "Meaning & Direction").fill = sub_navy_fill
        ws.cell(row, 2).font = white_bold
        ws.cell(row, 2).border = grid_border
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
        ws.row_dimensions[row].height = 22

        for heading in result.columns:
            meaning = metrics.get(heading)
            if meaning is None and ("Before" in heading or "After" in heading):
                base_metric = "RMSE" if "RMSE" in heading else ("PRDN (%)" if "PRDN" in heading else "P95 event retention (%)")
                direction = "Lower is better." if "RMSE" in heading or "PRDN" in heading else "Higher is better."
                stage = "before simulated network queue drops" if "Before" in heading else "after simulated network queue drops (missing samples interpolated)"
                meaning = f"{base_metric} measured {stage}. {direction}"

            if meaning:
                row += 1
                c1 = ws.cell(row, 1, heading)
                c1.font = Font(bold=True, color="17365D")
                c1.fill = zebra_fill
                c1.border = grid_border
                c1.alignment = Alignment(vertical="center")

                c2 = ws.cell(row, 2, meaning)
                c2.border = grid_border
                c2.alignment = Alignment(wrap_text=True, vertical="center")
                ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
                for mc in range(3, max_col + 1):
                    ws.cell(row, mc).border = grid_border
                ws.row_dimensions[row].height = 24

        row += 2
        ws.cell(row, 1, "ALGORITHM EXPLANATIONS").font = section_font
        row += 1
        ws.cell(row, 1, "Algorithm").fill = sub_navy_fill
        ws.cell(row, 1).font = white_bold
        ws.cell(row, 1).border = grid_border
        ws.cell(row, 2, "Selection Mechanism & Trade-Off Role").fill = sub_navy_fill
        ws.cell(row, 2).font = white_bold
        ws.cell(row, 2).border = grid_border
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
        ws.row_dimensions[row].height = 22

        for algorithm, meaning in algorithms.items():
            row += 1
            c1 = ws.cell(row, 1, algorithm)
            c1.font = Font(bold=True)
            c1.fill = zebra_fill
            c1.border = grid_border
            c1.alignment = Alignment(vertical="center")

            c2 = ws.cell(row, 2, meaning)
            c2.border = grid_border
            c2.alignment = Alignment(wrap_text=True, vertical="center")
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
            for mc in range(3, max_col + 1):
                ws.cell(row, mc).border = grid_border
            ws.row_dimensions[row].height = 26

        ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 18, 28)
        print(f"Added: {sheet_title} ({len(result)} rows)")

print(f"\nExcel report created: {output}")