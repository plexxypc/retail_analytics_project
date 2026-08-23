"""
Generates static PNG versions of the 18 EDA charts (matplotlib) for
embedding in the Word version of the static EDA report. Same data,
same navy/slate-teal/amber palette as the Plotly HTML report, since
Kaleido/Chrome isn't available in this sandboxed environment to
rasterize the Plotly figures directly.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

NAVY = "#1B2A4A"
SLATE_TEAL = "#2E86AB"
AMBER = "#E8A33D"
CORAL = "#C1666B"
SAGE = "#6B9080"
MUTED = "#5B6472"
GRID = "#E2E5EA"
BG = "#F7F8FA"
SEQ_PALETTE = [NAVY, SLATE_TEAL, AMBER, CORAL, SAGE, "#8785A2", "#4C6A8A", "#D9B26F"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": "#22282F",
    "text.color": "#22282F",
    "xtick.color": "#22282F",
    "ytick.color": "#22282F",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})

IMG_DIR = "outputs/chart_images"
os.makedirs(IMG_DIR, exist_ok=True)

df = pd.read_parquet("outputs/online_retail_clean.parquet")
sales = df[df["IsValidSale"]].copy()
sales_id = sales[sales["HasCustomerID"]].copy()
cancels = df[df["RecordType"] == "Cancellation"].copy()

manifest = []


def save(fig, idx, title, caption, tight=True):
    safe = f"{idx:02d}_" + "".join(c if c.isalnum() else "_" for c in title)[:50]
    path = os.path.join(IMG_DIR, f"{safe}.png")
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    manifest.append({"title": title, "caption": caption, "image": f"{safe}.png"})


def style_ax(ax):
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID)


def money_fmt(ax, axis="y"):
    fmt = mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


idx = 0

# 0. KPI summary (as a text/card grid image)
total_revenue = sales["Revenue"].sum()
total_orders = sales["Invoice"].nunique()
total_qty = int(sales["Quantity"].sum())
unique_customers = sales_id["CustomerID"].nunique()
aov = sales.groupby("Invoice")["Revenue"].sum().mean()
avg_qty_per_order = sales.groupby("Invoice")["Quantity"].sum().mean()
total_products = sales["StockCode"].nunique()
countries_served = sales["Country"].nunique()

kpis = [
    ("Total Revenue", f"£{total_revenue:,.0f}"),
    ("Total Orders", f"{total_orders:,}"),
    ("Total Quantity Sold", f"{total_qty:,}"),
    ("Unique Customers", f"{unique_customers:,}"),
    ("Avg Order Value", f"£{aov:,.2f}"),
    ("Avg Qty / Order", f"{avg_qty_per_order:,.1f}"),
    ("Products Sold", f"{total_products:,}"),
    ("Countries Served", f"{countries_served}"),
]
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.axis("off")
for i, (label, value) in enumerate(kpis):
    r, c = divmod(i, 4)
    x = c / 4
    y = 1 - r / 2
    ax.text(x + 0.02, y - 0.15, value, fontsize=19, fontweight="bold", color=NAVY, transform=ax.transAxes)
    ax.text(x + 0.02, y - 0.32, label, fontsize=11, color=MUTED, transform=ax.transAxes)
save(fig, idx, "KPI Summary",
     "Snapshot of overall business scale across the full Dec 2009 - Dec 2011 window.")
idx += 1

# 1. Monthly Revenue Trend
monthly = sales.groupby("MonthPeriod").agg(Revenue=("Revenue", "sum"), Orders=("Invoice", "nunique")).reset_index()
monthly = monthly.sort_values("MonthPeriod")
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(monthly["MonthPeriod"], monthly["Revenue"], color=NAVY, marker="o", markerfacecolor=AMBER,
        markeredgecolor=AMBER, linewidth=2)
ax.set_xticks(range(len(monthly)))
ax.set_xticklabels(monthly["MonthPeriod"], rotation=45, ha="right", fontsize=8)
money_fmt(ax)
style_ax(ax)
save(fig, idx, "Monthly Revenue Trend",
     "Revenue peaks each Oct-Nov (Christmas stock-up) then drops sharply in Dec-Feb; "
     "plan inventory and staffing ramp-up for September, not November.")
idx += 1

# 2. Monthly Orders Trend
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(monthly["MonthPeriod"], monthly["Orders"], color=SLATE_TEAL, marker="o", markerfacecolor=CORAL,
        markeredgecolor=CORAL, linewidth=2)
ax.set_xticks(range(len(monthly)))
ax.set_xticklabels(monthly["MonthPeriod"], rotation=45, ha="right", fontsize=8)
style_ax(ax)
save(fig, idx, "Monthly Orders Trend",
     "Order volume tracks revenue closely, confirming the Nov peak is driven by more "
     "orders, not just larger ones.")
idx += 1

# 3. Revenue by Country (top 15)
country_rev = sales.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
top15 = country_rev.head(15).sort_values()
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(top15.index, top15.values, color=SLATE_TEAL)
money_fmt(ax, axis="x")
style_ax(ax)
save(fig, idx, "Revenue by Country (Top 15)",
     "The UK dominates so heavily that every other country is a rounding error by "
     "comparison - international is a long thin tail, not a second market yet.")
idx += 1

# 4. Top 10 Countries by Sales
top10 = country_rev.head(10)
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(top10.index, top10.values, color=SEQ_PALETTE * 2)
ax.set_xticklabels(top10.index, rotation=40, ha="right")
money_fmt(ax)
style_ax(ax)
save(fig, idx, "Top 10 Countries by Sales",
     "Ireland, the Netherlands, Germany and France form a clear second tier worth "
     "modest, targeted international marketing spend.")
idx += 1

# 5. Revenue Contribution by Country (donut)
top9 = country_rev.head(9)
other = pd.Series({"Other": country_rev.iloc[9:].sum()})
donut_data = pd.concat([top9, other])
fig, ax = plt.subplots(figsize=(8, 8))
wedges, _, autotexts = ax.pie(donut_data.values, labels=donut_data.index, autopct="%1.1f%%",
                               colors=(SEQ_PALETTE + [MUTED]), pctdistance=0.8, startangle=90,
                               wedgeprops=dict(width=0.45, edgecolor="white"))
for t in autotexts:
    t.set_fontsize(8)
save(fig, idx, "Revenue Contribution by Country",
     "The UK alone contributes roughly 85% of revenue; the remaining ~40 countries "
     "combined make up the other 15%.")
idx += 1

# 6. Revenue by Quarter
quarter_rev = sales.groupby("Quarter")["Revenue"].sum().sort_index()
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(quarter_rev.index, quarter_rev.values, color=NAVY)
money_fmt(ax)
style_ax(ax)
save(fig, idx, "Revenue by Quarter",
     "Q4 is consistently the strongest quarter both years, confirming a structural "
     "holiday-season pattern rather than a one-off.")
idx += 1

# 7. Revenue by Weekday
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_rev = sales.groupby("Weekday")["Revenue"].sum().reindex(weekday_order)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(weekday_rev.index, weekday_rev.values, color=SLATE_TEAL)
money_fmt(ax)
style_ax(ax)
save(fig, idx, "Revenue by Weekday",
     "Saturday revenue is effectively zero - the business does not trade or process "
     "orders on Saturdays, which should inform any weekend promo planning.")
idx += 1

# 8. Revenue by Product (top 15)
prod_rev_full = sales.groupby("Description")["Revenue"].sum().sort_values(ascending=False)
top15p = prod_rev_full.head(15).sort_values()
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh([l[:40] for l in top15p.index], top15p.values, color=AMBER)
money_fmt(ax, axis="x")
style_ax(ax)
save(fig, idx, "Revenue by Product (Top 15)",
     "The Regency Cakestand 3 Tier is the single largest revenue line, worth roughly "
     "double most other top-15 products.")
idx += 1

# 9. Best Selling Products (quantity)
prod_qty = sales.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
prod_txn = sales.groupby("Description")["Invoice"].nunique()
top15q = prod_qty.head(15).sort_values()
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh([l[:40] for l in top15q.index], top15q.values, color=SAGE)
style_ax(ax)
save(fig, idx, "Best Selling Products (by Quantity)",
     "Note: two of the top-quantity items owe most of their volume to a single bulk "
     "order that was later cancelled - see the Anomalies section before reordering stock on this basis.")
idx += 1

# 10. Least Selling Products (min 5 txns)
qualifying = prod_txn[prod_txn >= 5].index
least = prod_qty[prod_qty.index.isin(qualifying)].sort_values().head(15)
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh([l[:40] for l in least.index], least.values, color=CORAL)
style_ax(ax)
save(fig, idx, "Least Selling Products (by Quantity, min. 5 transactions)",
     "These are established but chronically slow-moving SKUs - strong candidates for "
     "markdown or delisting rather than routine reorder.")
idx += 1

# 11. Highest Revenue Products
top15r = prod_rev_full.head(15).sort_values()
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh([l[:40] for l in top15r.index], top15r.values, color=NAVY)
money_fmt(ax, axis="x")
style_ax(ax)
save(fig, idx, "Highest Revenue Products",
     "Revenue leaders don't fully overlap with quantity leaders - cakestands and "
     "bunting earn more per unit than cheap paper-craft items.")
idx += 1

# 12. Lowest Revenue Products (min 5 txns)
lowest_rev = prod_rev_full[prod_rev_full.index.isin(qualifying)].sort_values().head(15)
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh([l[:40] for l in lowest_rev.index], lowest_rev.values, color=CORAL)
money_fmt(ax, axis="x")
style_ax(ax)
save(fig, idx, "Lowest Revenue Products (min. 5 transactions)",
     "These products sell reliably but generate negligible revenue - likely low-price "
     "add-on items; review whether they're worth the SKU/warehouse overhead.")
idx += 1

# 13. Quantity Sold by Product (distribution)
fig, ax = plt.subplots(figsize=(11, 4.5))
capped = prod_qty[prod_qty <= prod_qty.quantile(0.95)]
ax.hist(capped.values, bins=60, color=SLATE_TEAL, edgecolor="white")
ax.set_xlabel("Total Quantity Sold (per product)")
ax.set_ylabel("Number of Products")
style_ax(ax)
save(fig, idx, "Quantity Sold by Product (Distribution)",
     "Product-level demand is heavily right-skewed - most SKUs sell modestly, and a "
     "small set of hits sell in the tens of thousands of units (trimmed to 95th percentile for readability).")
idx += 1

# 14. Transactions per Product (top 15)
top15t = prod_txn.sort_values(ascending=False).head(15).sort_values()
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh([l[:40] for l in top15t.index], top15t.values, color=AMBER)
ax.set_xlabel("Number of Transactions")
style_ax(ax)
save(fig, idx, "Number of Transactions per Product (Top 15)",
     "The most frequently ordered products are small, low-cost items bought often - "
     "a different pattern from the high single-order-value products above.")
idx += 1

# 15. Top 20 Products - Revenue vs Quantity (dual axis)
top20 = sales.groupby("Description").agg(Revenue=("Revenue", "sum"), Quantity=("Quantity", "sum")) \
    .sort_values("Revenue", ascending=False).head(20)
fig, ax1 = plt.subplots(figsize=(13, 6))
x = np.arange(len(top20))
ax1.bar(x, top20["Revenue"].values, color=NAVY, label="Revenue (£)")
money_fmt(ax1)
ax1.set_xticks(x)
ax1.set_xticklabels([l[:22] for l in top20.index], rotation=75, ha="right", fontsize=7)
ax2 = ax1.twinx()
ax2.plot(x, top20["Quantity"].values, color=AMBER, marker="o", linewidth=2.5, label="Quantity Sold")
ax2.set_ylabel("Quantity Sold")
ax2.grid(False)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
style_ax(ax1)
save(fig, idx, "Top 20 Products - Revenue vs Quantity",
     "Revenue and quantity rank differently across the top 20 - some products earn "
     "through volume, others through higher unit price on fewer sales.")
idx += 1

# 16. Pareto Chart (80/20)
prod_rev_sorted = prod_rev_full.sort_values(ascending=False).reset_index()
prod_rev_sorted["CumulativePct"] = prod_rev_sorted["Revenue"].cumsum() / prod_rev_sorted["Revenue"].sum() * 100
prod_rev_sorted["Rank"] = range(1, len(prod_rev_sorted) + 1)
fig, ax1 = plt.subplots(figsize=(12, 5.5))
ax1.bar(prod_rev_sorted["Rank"], prod_rev_sorted["Revenue"], color=SLATE_TEAL, width=1.0)
money_fmt(ax1)
ax1.set_xlabel("Products, ranked by revenue (highest to lowest)")
ax2 = ax1.twinx()
ax2.plot(prod_rev_sorted["Rank"], prod_rev_sorted["CumulativePct"], color=CORAL, linewidth=2.5)
ax2.axhline(80, color=AMBER, linestyle="--", linewidth=1.5)
ax2.text(len(prod_rev_sorted) * 0.7, 82, "80% threshold", color=AMBER, fontsize=9)
ax2.set_ylabel("Cumulative % of Revenue")
ax2.set_ylim(0, 100)
ax2.grid(False)
style_ax(ax1)
save(fig, idx, "Pareto Chart - Revenue Concentration (80/20 Analysis)",
     "21.3% of the catalog (1,188 of 5,587 SKUs) generates 80% of revenue - a "
     "textbook Pareto pattern that should anchor inventory prioritization.")
idx += 1

# 17. Cancellation Value by Month
cancel_by_month = cancels.groupby("MonthPeriod")["Revenue"].sum().sort_index()
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(cancel_by_month.index, cancel_by_month.values, color=CORAL)
ax.set_xticklabels(cancel_by_month.index, rotation=45, ha="right", fontsize=8)
money_fmt(ax)
ax.set_ylabel("Cancellation Value (£, negative)")
style_ax(ax)
save(fig, idx, "Cancellation Value by Month",
     "Cancellations run at roughly 7% of gross revenue every month with no single "
     "runaway month - this is steady operational leakage, not a one-time event.")
idx += 1

with open("outputs/chart_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Generated {len(manifest)} chart PNGs in {IMG_DIR}")
print("Wrote chart_manifest.json")
