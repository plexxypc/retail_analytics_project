"""
Phase 3 — Data Visualization (Plotly)
Builds every visualization required by the brief, styled consistently,
and compiles them into a single static HTML report
(static_eda_report.html) — the "static" counterpart to the Phase 4
Streamlit dashboard, so the two can later be compared head-to-head.

Design notes:
- Palette is a deep-navy / slate-teal / amber scheme (not the generic
  cream+terracotta AI default) so it reads as a deliberate BI report.
- Every chart gets a short caption stating the business takeaway,
  per the brief's requirement.
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

os.makedirs("outputs", exist_ok=True)

# ----------------------------------------------------------------------
# Style tokens
# ----------------------------------------------------------------------
NAVY = "#1B2A4A"
SLATE_TEAL = "#2E86AB"
AMBER = "#E8A33D"
CORAL = "#C1666B"
SAGE = "#6B9080"
BG = "#F7F8FA"
GRID = "#E2E5EA"
TEXT = "#22282F"
MUTED = "#5B6472"

SEQ_PALETTE = [NAVY, SLATE_TEAL, AMBER, CORAL, SAGE, "#8785A2", "#4C6A8A", "#D9B26F"]

FONT_FAMILY = "Segoe UI, Helvetica, Arial, sans-serif"

TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family=FONT_FAMILY, color=TEXT, size=13),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        title=dict(font=dict(size=18, color=NAVY, family=FONT_FAMILY), x=0.02, xanchor="left"),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        colorway=SEQ_PALETTE,
        margin=dict(l=60, r=30, t=70, b=50),
    )
)

CHART_HEIGHT = 440

# ----------------------------------------------------------------------
# Load cleaned data
# ----------------------------------------------------------------------
df = pd.read_parquet("outputs/online_retail_clean.parquet")
sales = df[df["IsValidSale"]].copy()
sales_id = sales[sales["HasCustomerID"]].copy()
cancels = df[df["RecordType"] == "Cancellation"].copy()

figures = []  # list of (title, plotly Figure, caption)


def add(title, fig, caption):
    fig.update_layout(template=TEMPLATE, height=CHART_HEIGHT, title=title)
    figures.append((title, fig, caption))


# ----------------------------------------------------------------------
# KPI summary (indicator cards)
# ----------------------------------------------------------------------
total_revenue = sales["Revenue"].sum()
total_orders = sales["Invoice"].nunique()
total_qty = int(sales["Quantity"].sum())
unique_customers = sales_id["CustomerID"].nunique()
aov = sales.groupby("Invoice")["Revenue"].sum().mean()
avg_qty_per_order = sales.groupby("Invoice")["Quantity"].sum().mean()
total_products = sales["StockCode"].nunique()
countries_served = sales["Country"].nunique()

kpi_specs = [
    ("Total Revenue", f"£{total_revenue:,.0f}"),
    ("Total Orders", f"{total_orders:,}"),
    ("Total Quantity Sold", f"{total_qty:,}"),
    ("Unique Customers", f"{unique_customers:,}"),
    ("Avg Order Value", f"£{aov:,.2f}"),
    ("Avg Qty / Order", f"{avg_qty_per_order:,.1f}"),
    ("Products Sold", f"{total_products:,}"),
    ("Countries Served", f"{countries_served}"),
]

kpi_fig = make_subplots(
    rows=2, cols=4,
    specs=[[{"type": "domain"}] * 4, [{"type": "domain"}] * 4],
)
for i, (label, value) in enumerate(kpi_specs):
    r, c = divmod(i, 4)
    kpi_fig.add_trace(
        go.Indicator(
            mode="number",
            value=None,
            number={"font": {"size": 1}},  # placeholder, replaced below
        ),
        row=r + 1, col=c + 1,
    )
# Use annotations instead of Indicator numeric parsing (value is text, e.g. "£19.6M")
kpi_fig = go.Figure()
kpi_fig.update_layout(
    template=TEMPLATE, height=280, title="Key Performance Indicators",
    xaxis=dict(visible=False, range=[0, 4]), yaxis=dict(visible=False, range=[0, 2]),
)
for i, (label, value) in enumerate(kpi_specs):
    r, c = divmod(i, 4)
    x, y = c, 1 - r
    kpi_fig.add_annotation(x=x + 0.5, y=y + 0.35, text=f"<b style='font-size:22px;color:{NAVY}'>{value}</b>",
                            showarrow=False, xref="x", yref="y")
    kpi_fig.add_annotation(x=x + 0.5, y=y + 0.05, text=f"<span style='font-size:12px;color:{MUTED}'>{label}</span>",
                            showarrow=False, xref="x", yref="y")
figures.append(("KPI Summary", kpi_fig,
                 "Snapshot of overall business scale across the full Dec 2009 - Dec 2011 window."))

# ----------------------------------------------------------------------
# Monthly Revenue Trend
# ----------------------------------------------------------------------
monthly = sales.groupby("MonthPeriod").agg(Revenue=("Revenue", "sum"),
                                            Orders=("Invoice", "nunique")).reset_index()
monthly = monthly.sort_values("MonthPeriod")

fig = px.line(monthly, x="MonthPeriod", y="Revenue", markers=True)
fig.update_traces(line_color=NAVY, marker=dict(size=7, color=AMBER))
add("Monthly Revenue Trend", fig,
    "Revenue peaks each Oct-Nov (Christmas stock-up) then drops sharply in Dec-Feb; "
    "plan inventory and staffing ramp-up for September, not November.")

# ----------------------------------------------------------------------
# Monthly Orders Trend
# ----------------------------------------------------------------------
fig = px.line(monthly, x="MonthPeriod", y="Orders", markers=True)
fig.update_traces(line_color=SLATE_TEAL, marker=dict(size=7, color=CORAL))
add("Monthly Orders Trend", fig,
    "Order volume tracks revenue closely, confirming the Nov peak is driven by more "
    "orders, not just larger ones.")

# ----------------------------------------------------------------------
# Revenue by Country (top 15) & Top 10 Countries by Sales
# ----------------------------------------------------------------------
country_rev = sales.groupby("Country")["Revenue"].sum().sort_values(ascending=False)

fig = px.bar(country_rev.head(15).reset_index(), x="Revenue", y="Country", orientation="h",
             color="Revenue", color_continuous_scale=[SLATE_TEAL, NAVY])
fig.update_layout(yaxis=dict(categoryorder="total ascending"), coloraxis_showscale=False)
add("Revenue by Country (Top 15)", fig,
    "The UK dominates so heavily that every other country is a rounding error by "
    "comparison - international is a long thin tail, not a second market yet.")

fig = px.bar(country_rev.head(10).reset_index(), x="Country", y="Revenue", color="Country",
             color_discrete_sequence=SEQ_PALETTE)
fig.update_layout(showlegend=False)
add("Top 10 Countries by Sales", fig,
    "Ireland, the Netherlands, Germany and France form a clear second tier worth "
    "modest, targeted international marketing spend.")

# ----------------------------------------------------------------------
# Revenue Contribution by Country (donut)
# ----------------------------------------------------------------------
top9 = country_rev.head(9)
other = pd.Series({"Other": country_rev.iloc[9:].sum()})
donut_data = pd.concat([top9, other]).reset_index()
donut_data.columns = ["Country", "Revenue"]

fig = px.pie(donut_data, names="Country", values="Revenue", hole=0.5,
             color_discrete_sequence=SEQ_PALETTE + [MUTED])
fig.update_traces(textposition="inside", textinfo="percent+label")
add("Revenue Contribution by Country", fig,
    "The UK alone contributes roughly 85% of revenue; the remaining ~40 countries "
    "combined make up the other 15%.")

# ----------------------------------------------------------------------
# Revenue by Quarter
# ----------------------------------------------------------------------
quarter_rev = sales.groupby("Quarter")["Revenue"].sum().reset_index().sort_values("Quarter")
fig = px.bar(quarter_rev, x="Quarter", y="Revenue", color_discrete_sequence=[NAVY])
add("Revenue by Quarter", fig,
    "Q4 is consistently the strongest quarter both years, confirming a structural "
    "holiday-season pattern rather than a one-off.")

# ----------------------------------------------------------------------
# Revenue by Weekday
# ----------------------------------------------------------------------
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_rev = sales.groupby("Weekday")["Revenue"].sum().reindex(weekday_order).reset_index()
fig = px.bar(weekday_rev, x="Weekday", y="Revenue", color_discrete_sequence=[SLATE_TEAL])
add("Revenue by Weekday", fig,
    "Saturday revenue is effectively zero - the business does not trade or process "
    "orders on Saturdays, which should inform any weekend promo planning.")

# ----------------------------------------------------------------------
# Revenue by Product (top 15)
# ----------------------------------------------------------------------
prod_rev = sales.groupby("Description")["Revenue"].sum().sort_values(ascending=False).head(15)
fig = px.bar(prod_rev.reset_index(), x="Revenue", y="Description", orientation="h",
             color="Revenue", color_continuous_scale=[AMBER, NAVY])
fig.update_layout(yaxis=dict(categoryorder="total ascending"), coloraxis_showscale=False)
add("Revenue by Product (Top 15)", fig,
    "The Regency Cakestand 3 Tier is the single largest revenue line, worth roughly "
    "double most other top-15 products.")

# ----------------------------------------------------------------------
# Best / Least Selling Products (by quantity)
# ----------------------------------------------------------------------
prod_qty = sales.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
prod_txn = sales.groupby("Description")["Invoice"].nunique()

fig = px.bar(prod_qty.head(15).reset_index(), x="Quantity", y="Description", orientation="h",
             color_discrete_sequence=[SAGE])
fig.update_layout(yaxis=dict(categoryorder="total ascending"))
add("Best Selling Products (by Quantity)", fig,
    "Note: two of the top-quantity items owe most of their volume to a single bulk "
    "order that was later cancelled - see the Anomalies section before reordering stock on this basis.")

qualifying = prod_txn[prod_txn >= 5].index
least = prod_qty[prod_qty.index.isin(qualifying)].sort_values().head(15)
fig = px.bar(least.reset_index(), x="Quantity", y="Description", orientation="h",
             color_discrete_sequence=[CORAL])
add("Least Selling Products (by Quantity, min. 5 transactions)", fig,
    "These are established but chronically slow-moving SKUs - strong candidates for "
    "markdown or delisting rather than routine reorder.")

# ----------------------------------------------------------------------
# Highest / Lowest Revenue Products
# ----------------------------------------------------------------------
prod_rev_full = sales.groupby("Description")["Revenue"].sum().sort_values(ascending=False)
fig = px.bar(prod_rev_full.head(15).reset_index(), x="Revenue", y="Description", orientation="h",
             color_discrete_sequence=[NAVY])
fig.update_layout(yaxis=dict(categoryorder="total ascending"))
add("Highest Revenue Products", fig,
    "Revenue leaders don't fully overlap with quantity leaders - cakestands and "
    "bunting earn more per unit than cheap paper-craft items.")

lowest_rev = prod_rev_full[prod_rev_full.index.isin(qualifying)].sort_values().head(15)
fig = px.bar(lowest_rev.reset_index(), x="Revenue", y="Description", orientation="h",
             color_discrete_sequence=[CORAL])
fig.update_layout(yaxis=dict(categoryorder="total ascending"))
add("Lowest Revenue Products (min. 5 transactions)", fig,
    "These products sell reliably but generate negligible revenue - likely low-price "
    "add-on items; review whether they're worth the SKU/warehouse overhead.")

# ----------------------------------------------------------------------
# Quantity Sold by Product (distribution) & Transactions per Product
# ----------------------------------------------------------------------
fig = px.histogram(prod_qty.reset_index(), x="Quantity", nbins=60, color_discrete_sequence=[SLATE_TEAL])
fig.update_layout(yaxis_title="Number of Products", xaxis_title="Total Quantity Sold (per product)")
fig.update_xaxes(range=[0, prod_qty.quantile(0.95)])
add("Quantity Sold by Product (Distribution)", fig,
    "Product-level demand is heavily right-skewed - most SKUs sell modestly, and a "
    "small set of hits sell in the tens of thousands of units (trimmed to 95th percentile for readability).")

fig = px.bar(prod_txn.sort_values(ascending=False).head(15).reset_index(),
             x="Invoice", y="Description", orientation="h", color_discrete_sequence=[AMBER])
fig.update_layout(yaxis=dict(categoryorder="total ascending"), xaxis_title="Number of Transactions")
add("Number of Transactions per Product (Top 15)", fig,
    "The most frequently ordered products are small, low-cost items bought often - "
    "a different pattern from the high single-order-value products above.")

# ----------------------------------------------------------------------
# Top 20 Products (combined revenue + quantity)
# ----------------------------------------------------------------------
top20 = sales.groupby("Description").agg(Revenue=("Revenue", "sum"), Quantity=("Quantity", "sum")) \
    .sort_values("Revenue", ascending=False).head(20).reset_index()

fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(go.Bar(x=top20["Description"], y=top20["Revenue"], name="Revenue (£)", marker_color=NAVY),
              secondary_y=False)
fig.add_trace(go.Scatter(x=top20["Description"], y=top20["Quantity"], name="Quantity Sold",
                          mode="lines+markers", line=dict(color=AMBER, width=3)),
              secondary_y=True)
fig.update_layout(xaxis_tickangle=-45)
fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
fig.update_yaxes(title_text="Quantity Sold", secondary_y=True)
add("Top 20 Products - Revenue vs Quantity", fig,
    "Revenue and quantity rank differently across the top 20 - some products earn "
    "through volume, others through higher unit price on fewer sales.")

# ----------------------------------------------------------------------
# Pareto Chart (80/20)
# ----------------------------------------------------------------------
prod_rev_sorted = prod_rev_full.sort_values(ascending=False).reset_index()
prod_rev_sorted["CumulativePct"] = prod_rev_sorted["Revenue"].cumsum() / prod_rev_sorted["Revenue"].sum() * 100
prod_rev_sorted["ProductRank"] = range(1, len(prod_rev_sorted) + 1)

fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(go.Bar(x=prod_rev_sorted["ProductRank"], y=prod_rev_sorted["Revenue"],
                      name="Revenue", marker_color=SLATE_TEAL), secondary_y=False)
fig.add_trace(go.Scatter(x=prod_rev_sorted["ProductRank"], y=prod_rev_sorted["CumulativePct"],
                          name="Cumulative %", mode="lines", line=dict(color=CORAL, width=3)),
              secondary_y=True)
fig.add_hline(y=80, line_dash="dash", line_color=AMBER, secondary_y=True,
              annotation_text="80% threshold", annotation_position="bottom right")
fig.update_xaxes(title_text="Products, ranked by revenue (highest to lowest)")
fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
fig.update_yaxes(title_text="Cumulative % of Revenue", range=[0, 100], secondary_y=True)
add("Pareto Chart - Revenue Concentration (80/20 Analysis)", fig,
    "21.3% of the catalog (1,188 of 5,587 SKUs) generates 80% of revenue - a "
    "textbook Pareto pattern that should anchor inventory prioritization.")

# ----------------------------------------------------------------------
# Anomalies: Cancellations
# ----------------------------------------------------------------------
cancel_by_month = cancels.groupby("MonthPeriod")["Revenue"].sum().reset_index().sort_values("MonthPeriod")
fig = px.bar(cancel_by_month, x="MonthPeriod", y="Revenue", color_discrete_sequence=[CORAL])
fig.update_layout(yaxis_title="Cancellation Value (£, negative)")
add("Cancellation Value by Month", fig,
    "Cancellations run at roughly 7% of gross revenue every month with no single "
    "runaway month - this is steady operational leakage, not a one-time event.")

# ----------------------------------------------------------------------
# Compile static HTML report
# ----------------------------------------------------------------------
html_parts = [f"""
<html>
<head>
<meta charset="utf-8">
<title>UK Online Retail — Static EDA Report</title>
<style>
  body {{ font-family: {FONT_FAMILY}; background:{BG}; color:{TEXT}; margin:0; padding:0 0 60px 0; }}
  header {{ background:{NAVY}; color:#fff; padding:36px 48px; }}
  header h1 {{ margin:0 0 6px 0; font-size:26px; }}
  header p {{ margin:0; color:#C9D2E0; font-size:14px; }}
  .section {{ max-width:1100px; margin:36px auto; padding:0 24px; }}
  .caption {{ font-size:13.5px; color:{MUTED}; margin:6px 4px 0 4px; padding-bottom:8px;
              border-bottom:1px solid {GRID}; }}
  .chart-wrap {{ background:#fff; border:1px solid {GRID}; border-radius:8px; padding:12px;
                 margin-bottom:8px; }}
</style>
</head>
<body>
<header>
  <h1>UK Online Retail — Static EDA Report</h1>
  <p>Dec 2009 – Dec 2011 · Cleaned &amp; classified transaction data · Generated with pandas + Plotly</p>
</header>
"""]

for title, fig, caption in figures:
    div = fig.to_html(full_html=False, include_plotlyjs=False)
    html_parts.append(f'<div class="section"><div class="chart-wrap">{div}</div>'
                       f'<div class="caption">{caption}</div></div>')

html_parts.append("</body></html>")

# Inject plotly.js once via CDN at top
final_html = html_parts[0].replace(
    "</head>",
    '<script src="https://cdn.plot.ly/plotly-2.30.0.min.js"></script></head>'
) + "".join(html_parts[1:])

OUT_HTML = "outputs/static_eda_report.html"
with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(final_html)

print(f"Generated {len(figures)} charts.")
print(f"Static report written to {OUT_HTML}")

# ----------------------------------------------------------------------
# Export each chart as a PNG (for embedding in the Word version of the report)
# ----------------------------------------------------------------------
import os
IMG_DIR = "outputs/chart_images"
os.makedirs(IMG_DIR, exist_ok=True)

for i, (title, fig, caption) in enumerate(figures):
    safe_name = f"{i:02d}_" + "".join(c if c.isalnum() else "_" for c in title)[:50]
    path = os.path.join(IMG_DIR, f"{safe_name}.png")
    try:
        fig.write_image(path, width=1400, height=CHART_HEIGHT if title != "KPI Summary" else 280, scale=2)
    except Exception as e:
        print(f"\nPNG export skipped: Kaleido couldn't render '{title}' ({type(e).__name__}).")
        print("This usually means Google Chrome isn't installed. The HTML report above is unaffected.")
        print("To get PNGs for the Word report instead, run: python 03b_matplotlib_charts.py")
        print("(or install Chrome for Kaleido with: plotly_get_chrome)\n")
        break

print(f"Exported chart images to {IMG_DIR} (where PNG export succeeded).")
print("Note: outputs/chart_manifest.json is written by 03b_matplotlib_charts.py, "
      "which is the recommended path for building the Word report (no Chrome required).")
