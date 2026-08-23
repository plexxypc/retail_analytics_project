"""
Phase 1 — Data Cleaning
UK Online Retail Dataset (Online Retail II), Dec 2009 - Dec 2011

Loads both source files, merges them, and produces a single clean dataset
with every record classified rather than silently dropped. Anomalies are
FLAGGED, not deleted, so downstream analysis (and the reader) can see
exactly what was excluded from "valid sales" and why.
"""

import pandas as pd
import numpy as np
import os

os.makedirs("outputs", exist_ok=True)

RAW_FILE_1 = "data/online_retail_20092010.xlsx"   # Dec 2009 - Dec 2010
RAW_FILE_2 = "data/online_retail_20102011.xlsx"   # Dec 2010 - Dec 2011

OUT_PARQUET = "outputs/online_retail_clean.parquet"
OUT_CSV_SAMPLE = "outputs/online_retail_clean_sample.csv"

# Known non-merchandise stock codes present in this dataset (postage, bank
# charges, manual/admin entries, samples, test rows, etc.) — these are real
# rows but are not "products," so they would distort product-level KPIs
# (Top Products, Pareto chart) if left in unflagged.
NON_MERCHANDISE_CODES = {
    "POST", "DOT", "M", "BANK CHARGES", "D", "S", "CRUK", "ADJUST",
    "AMAZONFEE", "TEST001", "TEST002", "PADS", "C2",
}


def load_and_merge():
    df1 = pd.read_excel(RAW_FILE_1, sheet_name="Year 2009-2010")
    df2 = pd.read_excel(RAW_FILE_2, sheet_name="Year 2010-2011")

    # Both files share identical schema, so no column reconciliation is
    # needed beyond a rename for downstream convenience.
    rename_map = {"Customer ID": "CustomerID", "Price": "UnitPrice"}
    df1 = df1.rename(columns=rename_map)
    df2 = df2.rename(columns=rename_map)

    df = pd.concat([df1, df2], ignore_index=True)

    # Invoice/StockCode are mixed-type in the raw files (numeric-looking
    # invoice numbers alongside 'C...' cancellations, 'A...' adjustments,
    # and alphanumeric stock codes) — force to string for consistency.
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)

    rows_before_dedup = len(df)

    # ASSUMPTION: the two source files overlap for 1-9 Dec 2010 (confirmed:
    # identical Invoice/StockCode/Quantity/Price/CustomerID rows appear in
    # both). We drop exact full-row duplicates created by that overlap.
    df = df.drop_duplicates()
    rows_after_dedup = len(df)

    log = {
        "rows_file_1": len(df1),
        "rows_file_2": len(df2),
        "rows_combined_raw": rows_before_dedup,
        "duplicate_rows_removed_from_file_overlap": rows_before_dedup - rows_after_dedup,
        "rows_after_dedup": rows_after_dedup,
    }
    return df, log


def classify_and_engineer(df):
    df = df.copy()

    is_cancellation = df["Invoice"].astype(str).str.startswith("C")
    is_bad_debt_adj = df["Invoice"].astype(str).str.startswith("A")
    is_non_merch = df["StockCode"].astype(str).isin(NON_MERCHANDISE_CODES)

    # Manual stock adjustments: negative quantity on a normal invoice number
    # (not a cancellation, not a bad-debt entry) — e.g. "lost", "damages".
    is_manual_adjustment = (df["Quantity"] < 0) & (~is_cancellation) & (~is_bad_debt_adj)

    conditions = [is_bad_debt_adj, is_cancellation, is_manual_adjustment]
    choices = ["BadDebtAdjustment", "Cancellation", "ManualStockAdjustment"]
    df["RecordType"] = np.select(conditions, choices, default="Sale")

    df["IsNonMerchandise"] = is_non_merch
    df["HasCustomerID"] = df["CustomerID"].notna()

    # A "valid sale" line is a normal Sale record, for a real product,
    # with positive quantity and a positive price. This is the population
    # used for revenue/KPI/product analysis unless stated otherwise.
    df["IsValidSale"] = (
        (df["RecordType"] == "Sale")
        & (~df["IsNonMerchandise"])
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    )

    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["MonthPeriod"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["Quarter"] = df["InvoiceDate"].dt.to_period("Q").astype(str)
    df["Weekday"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    # Light text cleanup: Description has leading/trailing whitespace and
    # inconsistent casing in the raw data.
    df["Description"] = df["Description"].astype(str).str.strip()
    df["Country"] = df["Country"].astype(str).str.strip()
    # "Unspecified" is an existing raw value, not something we introduce
    df.loc[df["Description"].isin(["nan", ""]), "Description"] = np.nan

    return df


def build_summary(df, load_log):
    summary = dict(load_log)
    summary["total_rows_final"] = len(df)
    summary["valid_sale_rows"] = int(df["IsValidSale"].sum())
    summary["cancellation_rows"] = int((df["RecordType"] == "Cancellation").sum())
    summary["manual_adjustment_rows"] = int((df["RecordType"] == "ManualStockAdjustment").sum())
    summary["bad_debt_adjustment_rows"] = int((df["RecordType"] == "BadDebtAdjustment").sum())
    summary["non_merchandise_rows"] = int(df["IsNonMerchandise"].sum())
    summary["zero_or_negative_price_sale_rows_excluded"] = int(
        ((df["RecordType"] == "Sale") & (~df["IsNonMerchandise"]) & (df["UnitPrice"] <= 0)).sum()
    )
    summary["missing_customer_id_rows"] = int((~df["HasCustomerID"]).sum())
    summary["missing_customer_id_pct"] = round(100 * (~df["HasCustomerID"]).mean(), 2)
    summary["date_range"] = f"{df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}"
    summary["unique_customers"] = int(df.loc[df["HasCustomerID"], "CustomerID"].nunique())
    summary["unique_countries"] = int(df["Country"].nunique())
    summary["unique_invoices_valid_sales"] = int(df.loc[df["IsValidSale"], "Invoice"].nunique())
    summary["total_valid_revenue_gbp"] = round(df.loc[df["IsValidSale"], "Revenue"].sum(), 2)
    summary["total_cancellation_value_gbp"] = round(
        df.loc[df["RecordType"] == "Cancellation", "Revenue"].sum(), 2
    )
    return summary


if __name__ == "__main__":
    df_raw, load_log = load_and_merge()
    df_clean = classify_and_engineer(df_raw)
    summary = build_summary(df_clean, load_log)

    df_clean.to_parquet(OUT_PARQUET, index=False)
    df_clean.sample(min(2000, len(df_clean)), random_state=42).to_csv(OUT_CSV_SAMPLE, index=False)

    print("=== PHASE 1 CLEANING SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print()
    print("=== RecordType breakdown ===")
    print(df_clean["RecordType"].value_counts())
