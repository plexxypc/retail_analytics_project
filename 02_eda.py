"""
Phase 2 — Exploratory Data Analysis
Uses the cleaned dataset from Phase 1 (online_retail_clean.parquet).

Unless stated otherwise, all revenue/product/geography metrics use the
`IsValidSale` population (real product, positive qty, positive price,
Sale record type, not postage/fees/samples). Customer-behavior metrics
additionally require HasCustomerID == True.

Each objective prints its numbers to stdout; interpretation notes are
in the accompanying summary, not hardcoded here, so the numbers stay
the single source of truth.
"""

import pandas as pd
import numpy as np

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

df = pd.read_parquet("outputs/online_retail_clean.parquet")

sales = df[df["IsValidSale"]].copy()
sales_id = sales[sales["HasCustomerID"]].copy()   # for customer-level metrics only
cancels = df[df["RecordType"] == "Cancellation"].copy()

print("=" * 70)
print("OBJECTIVE 1 — OVERVIEW OF RETAIL SALES PERFORMANCE")
print("=" * 70)

total_revenue = sales["Revenue"].sum()
total_orders = sales["Invoice"].nunique()
total_qty = sales["Quantity"].sum()
unique_customers = sales_id["CustomerID"].nunique()
aov = sales.groupby("Invoice")["Revenue"].sum().mean()
avg_qty_per_order = sales.groupby("Invoice")["Quantity"].sum().mean()
total_products = sales["StockCode"].nunique()
countries_served = sales["Country"].nunique()

kpis = {
    "Total Revenue (GBP)": round(total_revenue, 2),
    "Total Orders (Invoices)": total_orders,
    "Total Quantity Sold": int(total_qty),
    "Unique Customers": unique_customers,
    "Average Order Value (GBP)": round(aov, 2),
    "Average Quantity per Order": round(avg_qty_per_order, 2),
    "Total Distinct Products Sold": total_products,
    "Countries Served": countries_served,
}
for k, v in kpis.items():
    print(f"{k}: {v}")

print()
print("=" * 70)
print("OBJECTIVE 2 — CUSTOMER PURCHASING BEHAVIOR")
print("=" * 70)

cust_orders = sales_id.groupby("CustomerID")["Invoice"].nunique()
cust_revenue = sales_id.groupby("CustomerID")["Revenue"].sum()
cust_first = sales_id.groupby("CustomerID")["InvoiceDate"].min()
cust_last = sales_id.groupby("CustomerID")["InvoiceDate"].max()

repeat_customers = (cust_orders > 1).sum()
repeat_rate = repeat_customers / len(cust_orders)

print(f"Customers with only 1 order: {(cust_orders == 1).sum()} ({(cust_orders==1).mean():.1%})")
print(f"Repeat customers (2+ orders): {repeat_customers} ({repeat_rate:.1%})")
print(f"Avg orders per customer: {cust_orders.mean():.2f}")
print(f"Avg revenue per customer (CLV proxy): £{cust_revenue.mean():.2f}")
print(f"Median revenue per customer: £{cust_revenue.median():.2f}")
print()
print("Top 10 customers by revenue:")
print(cust_revenue.sort_values(ascending=False).head(10).round(2))

# Simple recency snapshot (dataset's own max date as "today")
snapshot_date = sales_id["InvoiceDate"].max() + pd.Timedelta(days=1)
recency = (snapshot_date - cust_last).dt.days
print()
print("Recency (days since last order) distribution:")
print(recency.describe().round(1))

print()
print("=" * 70)
print("OBJECTIVE 3 — HIGH-PERFORMING PRODUCTS / CATEGORIES")
print("=" * 70)

prod_qty = sales.groupby(["StockCode", "Description"])["Quantity"].sum().sort_values(ascending=False)
prod_rev = sales.groupby(["StockCode", "Description"])["Revenue"].sum().sort_values(ascending=False)
prod_txn = sales.groupby(["StockCode", "Description"])["Invoice"].nunique().sort_values(ascending=False)

print("Top 10 products by quantity sold:")
print(prod_qty.head(10))
print()
print("Top 10 products by revenue:")
print(prod_rev.head(10).round(2))
print()
print("Bottom 10 products by revenue (among products sold 5+ times, to exclude one-off noise):")
qualifying = prod_txn[prod_txn >= 5].index
print(prod_rev.loc[prod_rev.index.isin(qualifying)].sort_values().head(10).round(2))

# Pareto check
prod_rev_sorted = prod_rev.sort_values(ascending=False)
cum_share = (prod_rev_sorted.cumsum() / prod_rev_sorted.sum())
n_products_for_80pct = (cum_share <= 0.80).sum() + 1
pct_products_for_80pct = n_products_for_80pct / len(prod_rev_sorted)
print()
print(f"Products needed to reach 80% of revenue: {n_products_for_80pct} of {len(prod_rev_sorted)} "
      f"({pct_products_for_80pct:.1%} of the catalog)")

print()
print("=" * 70)
print("OBJECTIVE 4 — SALES TRENDS OVER TIME")
print("=" * 70)

monthly_rev = sales.groupby("MonthPeriod")["Revenue"].sum().sort_index()
monthly_orders = sales.groupby("MonthPeriod")["Invoice"].nunique().sort_index()
print("Monthly revenue:")
print(monthly_rev.round(2))
print()
weekday_rev = sales.groupby("Weekday")["Revenue"].sum().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)
print("Revenue by weekday:")
print(weekday_rev.round(2))
print()
quarter_rev = sales.groupby("Quarter")["Revenue"].sum().sort_index()
print("Revenue by quarter:")
print(quarter_rev.round(2))
print()
hourly_rev = sales.groupby("Hour")["Revenue"].sum().sort_index()
print("Revenue by hour of day:")
print(hourly_rev.round(2))

print()
print("=" * 70)
print("OBJECTIVE 5 — GEOGRAPHIC DISTRIBUTION OF SALES")
print("=" * 70)

country_rev = sales.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
country_share = (country_rev / country_rev.sum() * 100).round(2)
country_orders = sales.groupby("Country")["Invoice"].nunique().sort_values(ascending=False)

geo = pd.DataFrame({
    "Revenue": country_rev,
    "RevenueSharePct": country_share,
    "Orders": country_orders,
}).sort_values("Revenue", ascending=False)
print("Top 10 countries by revenue:")
print(geo.head(10))
print()
uk_share = country_share.get("United Kingdom", 0)
print(f"UK share of total revenue: {uk_share}%")
print(f"Non-UK share of total revenue: {100 - uk_share:.2f}%")

print()
print("=" * 70)
print("OBJECTIVE 6 — ANOMALIES: RETURNS AND CANCELLATIONS")
print("=" * 70)

cancel_value = cancels["Revenue"].sum()
cancel_count = cancels["Invoice"].nunique()
cancel_rate_by_orders = cancel_count / (total_orders + cancel_count)

print(f"Cancellation line items: {len(cancels)}")
print(f"Cancelled invoices: {cancel_count}")
print(f"Cancellation value (negative = refunded revenue): £{cancel_value:,.2f}")
print(f"Cancelled orders as % of (valid + cancelled) orders: {cancel_rate_by_orders:.2%}")
print(f"Cancellation value as % of gross valid-sale revenue: {abs(cancel_value)/total_revenue:.2%}")

cancel_by_country = cancels.groupby("Country")["Revenue"].sum().sort_values().head(10)
print()
print("Top 10 countries by cancellation value (most negative):")
print(cancel_by_country.round(2))

cancel_by_product = cancels.groupby(["StockCode", "Description"])["Quantity"].sum().sort_values().head(10)
print()
print("Top 10 most-cancelled products by quantity:")
print(cancel_by_product)

print()
print("=" * 70)
print("OBJECTIVE 7 — DATA POINTS FOR INVENTORY / MARKETING / RETENTION DECISIONS")
print("=" * 70)

# One-time vs repeat revenue split (retention lens)
repeat_ids = cust_orders[cust_orders > 1].index
one_time_ids = cust_orders[cust_orders == 1].index
repeat_revenue = cust_revenue.loc[repeat_ids].sum()
one_time_revenue = cust_revenue.loc[one_time_ids].sum()
print(f"Revenue from repeat customers: £{repeat_revenue:,.2f} ({repeat_revenue/cust_revenue.sum():.1%})")
print(f"Revenue from one-time customers: £{one_time_revenue:,.2f} ({one_time_revenue/cust_revenue.sum():.1%})")

# Slow movers: products with very low transaction counts (inventory risk)
slow_movers = prod_txn[prod_txn <= 2]
print(f"\nProducts sold in 2 or fewer transactions (long-tail / inventory risk): {len(slow_movers)} "
      f"of {sales['StockCode'].nunique()} ({len(slow_movers)/sales['StockCode'].nunique():.1%})")

print("\nDone. See accompanying written summary for business interpretation of each objective.")
