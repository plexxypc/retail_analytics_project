"""
Phase 4 — Interactive Dashboard (Streamlit)
UK Online Retail Dataset, Dec 2009 - Dec 2011

Self-contained: reads the two raw Excel files directly and applies the
same cleaning/classification logic as Phase 1, cached so it only runs
once per session. Drop this file in the same folder as the two source
Excel files and run:

    streamlit run app.py

Mirrors every KPI and visualization from the static EDA report (Phases
2-3) so the two can be compared head-to-head, but everything here is
filterable by date range, country, product, and customer.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ----------------------------------------------------------------------
# Page config & style tokens (match the static report's palette)
# ----------------------------------------------------------------------
st.set_page_config(page_title="UK Online Retail Dashboard", layout="wide",
                    initial_sidebar_state="expanded")

NAVY = "#1B2A4A"
SLATE_TEAL = "#2E86AB"
AMBER = "#E8A33D"
CORAL = "#C1666B"
SAGE = "#6B9080"
MUTED = "#5B6472"
SEQ_PALETTE = [NAVY, SLATE_TEAL, AMBER, CORAL, SAGE, "#8785A2", "#4C6A8A", "#D9B26F"]

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", color="#22282F", size=13),
        colorway=SEQ_PALETTE,
        margin=dict(l=50, r=20, t=50, b=40),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
)

st.markdown(f"""
<style>
    .stMetric {{ background-color: #F7F8FA; border: 1px solid #E2E5EA; border-radius: 8px;
                 padding: 10px 14px; }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
    h1, h2, h3 {{ color: {NAVY}; }}
</style>
""", unsafe_allow_html=True)

RAW_FILE_1 = "data/online_retail_20092010.xlsx"   # Dec 2009 - Dec 2010
RAW_FILE_2 = "data/online_retail_20102011.xlsx"   # Dec 2010 - Dec 2011
PARQUET_CACHE = "outputs/online_retail_clean.parquet"  # written by 01_data_cleaning.py

NON_MERCHANDISE_CODES = {
    "POST", "DOT", "M", "BANK CHARGES", "D", "S", "CRUK", "ADJUST",
    "AMAZONFEE", "TEST001", "TEST002", "PADS", "C2",
}


# ----------------------------------------------------------------------
# Data loading & cleaning (same logic as Phase 1), cached
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Loading transaction data...")
def load_and_clean_data():
    import os
    os.makedirs("outputs", exist_ok=True)

    # Fast path: if 01_data_cleaning.py has already been run, reuse its
    # output instead of re-reading and re-cleaning ~1M raw Excel rows
    # (which takes well over a minute on these file sizes).
    if os.path.exists(PARQUET_CACHE):
        return pd.read_parquet(PARQUET_CACHE)

    df1 = pd.read_excel(RAW_FILE_1, sheet_name="Year 2009-2010")
    df2 = pd.read_excel(RAW_FILE_2, sheet_name="Year 2010-2011")

    rename_map = {"Customer ID": "CustomerID", "Price": "UnitPrice"}
    df1 = df1.rename(columns=rename_map)
    df2 = df2.rename(columns=rename_map)

    df = pd.concat([df1, df2], ignore_index=True)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df = df.drop_duplicates()  # removes the Dec 2010 file-overlap duplicates

    is_cancellation = df["Invoice"].str.startswith("C")
    is_bad_debt_adj = df["Invoice"].str.startswith("A")
    is_non_merch = df["StockCode"].isin(NON_MERCHANDISE_CODES)
    is_manual_adjustment = (df["Quantity"] < 0) & (~is_cancellation) & (~is_bad_debt_adj)

    conditions = [is_bad_debt_adj, is_cancellation, is_manual_adjustment]
    choices = ["BadDebtAdjustment", "Cancellation", "ManualStockAdjustment"]
    df["RecordType"] = np.select(conditions, choices, default="Sale")

    df["IsNonMerchandise"] = is_non_merch
    df["HasCustomerID"] = df["CustomerID"].notna()
    df["IsValidSale"] = (
        (df["RecordType"] == "Sale") & (~df["IsNonMerchandise"])
        & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)
    )
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["MonthPeriod"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["Quarter"] = df["InvoiceDate"].dt.to_period("Q").astype(str)
    df["Weekday"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    df["Description"] = df["Description"].astype(str).str.strip()
    df["Country"] = df["Country"].astype(str).str.strip()
    df.loc[df["Description"].isin(["nan", ""]), "Description"] = np.nan

    try:
        df.to_parquet(PARQUET_CACHE, index=False)  # cache to disk for next run
    except Exception:
        pass  # non-fatal if parquet engine is unavailable

    return df


try:
    raw_df = load_and_clean_data()
except FileNotFoundError:
    st.error(
        f"Couldn't find the source data. Either place **{RAW_FILE_1}** and **{RAW_FILE_2}** "
        f"in the same folder as this app, or run `01_data_cleaning.py` first to generate "
        f"**{PARQUET_CACHE}**, then rerun `streamlit run app.py`."
    )
    st.stop()

# ----------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------
st.sidebar.title("Filters")

min_date = raw_df["InvoiceDate"].min().date()
max_date = raw_df["InvoiceDate"].max().date()
default_start = max(min_date, max_date - pd.Timedelta(days=365))

date_range = st.sidebar.date_input(
    "Date range", value=(default_start, max_date),
    min_value=min_date, max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = default_start, max_date

all_countries = sorted(raw_df["Country"].dropna().unique())
selected_countries = st.sidebar.multiselect("Country", options=all_countries, default=[])

all_products = sorted(raw_df.loc[raw_df["IsValidSale"], "Description"].dropna().unique())
selected_products = st.sidebar.multiselect("Product", options=all_products, default=[])

customer_input = st.sidebar.text_input("Customer ID (exact match, optional)", value="")

st.sidebar.caption(
    f"Data covers {min_date} to {max_date}. Default view shows the trailing 12 months."
)

# ----------------------------------------------------------------------
# Apply filters
# ----------------------------------------------------------------------
# NOTE: date/country/product/customer filters are applied once, independent
# of record type. Sales and cancellations are then derived separately from
# that common filtered set — this is deliberate: cancellations must always
# reach the Anomalies tab, regardless of what's shown elsewhere. Combining
# a single "Show: valid sales only" toggle with a shared `filtered` frame
# previously stripped out every cancellation before the Anomalies tab ever
# saw them (they defaulted to zero as a result).
common_mask = (raw_df["InvoiceDate"].dt.date >= start_date) & (raw_df["InvoiceDate"].dt.date <= end_date)

if selected_countries:
    common_mask &= raw_df["Country"].isin(selected_countries)
if selected_products:
    common_mask &= raw_df["Description"].isin(selected_products)
if customer_input.strip():
    try:
        cid = float(customer_input.strip())
        common_mask &= raw_df["CustomerID"] == cid
    except ValueError:
        st.sidebar.warning("Customer ID must be numeric.")

filtered = raw_df[common_mask].copy()
sales = filtered[filtered["IsValidSale"]].copy()
sales_id = sales[sales["HasCustomerID"]].copy()
cancels = filtered[filtered["RecordType"] == "Cancellation"].copy()

if sales.empty:
    st.warning("No valid-sale records match the current filters. Try widening the date range or clearing filters.")
    st.stop()

# ----------------------------------------------------------------------
# Header + KPI row
# ----------------------------------------------------------------------
st.title("UK Online Retail — Interactive Dashboard")
st.caption(f"Showing {start_date} to {end_date}"
           + (f" · {len(selected_countries)} countries" if selected_countries else "")
           + (f" · {len(selected_products)} products" if selected_products else "")
           + (f" · Customer {customer_input}" if customer_input.strip() else ""))

total_revenue = sales["Revenue"].sum()
total_orders = sales["Invoice"].nunique()
total_qty = int(sales["Quantity"].sum())
unique_customers = sales_id["CustomerID"].nunique()
aov = sales.groupby("Invoice")["Revenue"].sum().mean() if total_orders else 0
avg_qty_per_order = sales.groupby("Invoice")["Quantity"].sum().mean() if total_orders else 0
total_products = sales["StockCode"].nunique()
countries_served = sales["Country"].nunique()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Revenue", f"£{total_revenue:,.0f}")
k2.metric("Total Orders", f"{total_orders:,}")
k3.metric("Total Quantity Sold", f"{total_qty:,}")
k4.metric("Unique Customers", f"{unique_customers:,}")

k5, k6, k7, k8 = st.columns(4)
k5.metric("Avg Order Value", f"£{aov:,.2f}")
k6.metric("Avg Qty / Order", f"{avg_qty_per_order:,.1f}")
k7.metric("Products Sold", f"{total_products:,}")
k8.metric("Countries Served", f"{countries_served}")

st.divider()

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab_trends, tab_customers, tab_geo, tab_products, tab_anomalies = st.tabs(
    ["📈 Trends", "🧑‍🤝‍🧑 Customers", "🌍 Geography", "📦 Products", "⚠️ Anomalies"]
)

# ---- TRENDS TAB ----
with tab_trends:
    col1, col2 = st.columns(2)

    monthly = sales.groupby("MonthPeriod").agg(Revenue=("Revenue", "sum"),
                                                 Orders=("Invoice", "nunique")).reset_index().sort_values("MonthPeriod")
    fig = px.line(monthly, x="MonthPeriod", y="Revenue", markers=True, title="Monthly Revenue Trend")
    fig.update_traces(line_color=NAVY, marker=dict(color=AMBER, size=7))
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col1.plotly_chart(fig, width="stretch")

    fig = px.line(monthly, x="MonthPeriod", y="Orders", markers=True, title="Monthly Orders Trend")
    fig.update_traces(line_color=SLATE_TEAL, marker=dict(color=CORAL, size=7))
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col2.plotly_chart(fig, width="stretch")

    col3, col4 = st.columns(2)

    quarter_rev = sales.groupby("Quarter")["Revenue"].sum().reset_index().sort_values("Quarter")
    fig = px.bar(quarter_rev, x="Quarter", y="Revenue", title="Revenue by Quarter",
                  color_discrete_sequence=[NAVY])
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col3.plotly_chart(fig, width="stretch")

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_rev = sales.groupby("Weekday")["Revenue"].sum().reindex(weekday_order).reset_index()
    fig = px.bar(weekday_rev, x="Weekday", y="Revenue", title="Revenue by Weekday",
                  color_discrete_sequence=[SLATE_TEAL])
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col4.plotly_chart(fig, width="stretch")

# ---- CUSTOMERS TAB ----
with tab_customers:
    if sales_id.empty:
        st.info("No transactions with an identified customer match the current filters.")
    else:
        cust_orders = sales_id.groupby("CustomerID")["Invoice"].nunique()
        cust_revenue = sales_id.groupby("CustomerID")["Revenue"].sum()

        repeat_ids = cust_orders[cust_orders > 1].index
        one_time_ids = cust_orders[cust_orders == 1].index
        repeat_count = len(repeat_ids)
        one_time_count = len(one_time_ids)
        repeat_rate = repeat_count / len(cust_orders) if len(cust_orders) else 0
        repeat_revenue = cust_revenue.loc[repeat_ids].sum()
        one_time_revenue = cust_revenue.loc[one_time_ids].sum()
        total_cust_revenue = cust_revenue.sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Repeat Customers", f"{repeat_count:,}", f"{repeat_rate:.1%} of customers")
        c2.metric("One-Time Customers", f"{one_time_count:,}", f"{1 - repeat_rate:.1%} of customers")
        c3.metric("Revenue from Repeat Customers",
                   f"£{repeat_revenue:,.0f}",
                   f"{repeat_revenue / total_cust_revenue:.1%} of revenue" if total_cust_revenue else "N/A")
        c4.metric("Avg Revenue per Customer (CLV proxy)", f"£{cust_revenue.mean():,.2f}")

        col1, col2 = st.columns(2)

        split_df = pd.DataFrame({
            "Segment": ["Repeat Customers", "One-Time Customers"],
            "Revenue": [repeat_revenue, one_time_revenue],
        })
        fig = px.pie(split_df, names="Segment", values="Revenue", hole=0.5,
                     title="Revenue Share: Repeat vs. One-Time Customers",
                     color_discrete_sequence=[NAVY, CORAL])
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(template=PLOTLY_TEMPLATE)
        col1.plotly_chart(fig, width="stretch")

        orders_dist = cust_orders.reset_index(name="Orders")
        fig = px.histogram(orders_dist, x="Orders", nbins=30,
                            title="Distribution: Orders per Customer",
                            color_discrete_sequence=[SLATE_TEAL])
        fig.update_layout(template=PLOTLY_TEMPLATE, yaxis_title="Number of Customers")
        col2.plotly_chart(fig, width="stretch")

        top_n = st.slider("Number of top customers to show", min_value=5, max_value=25, value=10, step=5)
        top_cust = cust_revenue.sort_values(ascending=False).head(top_n).reset_index()
        top_cust.columns = ["CustomerID", "Revenue"]
        top_cust["CustomerID"] = top_cust["CustomerID"].astype(int).astype(str)
        top_cust["Orders"] = top_cust["CustomerID"].astype(float).map(cust_orders).astype(int)
        top_cust["% of Total Revenue"] = (
            (top_cust["Revenue"] / total_cust_revenue * 100).round(2) if total_cust_revenue else 0
        )
        top_cust["Cumulative %"] = top_cust["% of Total Revenue"].cumsum().round(2)
        top_cust["Revenue"] = top_cust["Revenue"].round(2)

        st.subheader(f"Top {top_n} Customers by Revenue")
        st.dataframe(
            top_cust[["CustomerID", "Revenue", "% of Total Revenue", "Cumulative %", "Orders"]],
            width="stretch", hide_index=True,
            column_config={
                "Revenue": st.column_config.NumberColumn(format="£%.2f"),
                "% of Total Revenue": st.column_config.NumberColumn(format="%.2f%%"),
                "Cumulative %": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        st.caption(
            f"These {top_n} customers together account for "
            f"{top_cust['% of Total Revenue'].sum():.1f}% of total revenue from identified customers."
        )

# ---- GEOGRAPHY TAB ----
with tab_geo:
    country_rev = sales.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    country_orders = sales.groupby("Country")["Invoice"].nunique()

    col1, col2 = st.columns([3, 2])

    fig = px.bar(country_rev.head(15).sort_values().reset_index(), x="Revenue", y="Country",
                 orientation="h", title="Revenue by Country (Top 15)",
                 color="Revenue", color_continuous_scale=[SLATE_TEAL, NAVY])
    fig.update_layout(template=PLOTLY_TEMPLATE, coloraxis_showscale=False)
    col1.plotly_chart(fig, width="stretch")

    top9 = country_rev.head(9)
    other = pd.Series({"Other": country_rev.iloc[9:].sum()}) if len(country_rev) > 9 else pd.Series(dtype=float)
    donut_data = pd.concat([top9, other]).reset_index()
    donut_data.columns = ["Country", "Revenue"]
    fig = px.pie(donut_data, names="Country", values="Revenue", hole=0.5,
                 title="Revenue Contribution by Country", color_discrete_sequence=SEQ_PALETTE + [MUTED])
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col2.plotly_chart(fig, width="stretch")

    fig = px.bar(country_rev.head(10).reset_index(), x="Country", y="Revenue",
                 title="Top 10 Countries by Sales", color="Country", color_discrete_sequence=SEQ_PALETTE)
    fig.update_layout(template=PLOTLY_TEMPLATE, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Country-level data table"):
        geo_table = pd.DataFrame({
            "Revenue": country_rev,
            "Revenue Share %": (country_rev / country_rev.sum() * 100).round(2),
            "Orders": country_orders,
        }).sort_values("Revenue", ascending=False)
        st.dataframe(geo_table, width="stretch")

# ---- PRODUCTS TAB ----
with tab_products:
    prod_qty = sales.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
    prod_rev = sales.groupby("Description")["Revenue"].sum().sort_values(ascending=False)
    prod_txn = sales.groupby("Description")["Invoice"].nunique()

    n = st.slider("Number of top/bottom products to show", min_value=5, max_value=30, value=15, step=5)
    min_txn = st.slider("Minimum transactions to qualify for 'lowest' rankings (filters out one-off noise)",
                         min_value=1, max_value=20, value=5)

    col1, col2 = st.columns(2)
    fig = px.bar(prod_rev.head(n).sort_values().reset_index(), x="Revenue", y="Description",
                 orientation="h", title=f"Highest Revenue Products (Top {n})",
                 color_discrete_sequence=[NAVY])
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col1.plotly_chart(fig, width="stretch")

    qualifying = prod_txn[prod_txn >= min_txn].index
    lowest_rev = prod_rev[prod_rev.index.isin(qualifying)].sort_values().head(n)
    fig = px.bar(lowest_rev.reset_index(), x="Revenue", y="Description", orientation="h",
                 title=f"Lowest Revenue Products (min. {min_txn} transactions)",
                 color_discrete_sequence=[CORAL])
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col2.plotly_chart(fig, width="stretch")

    col3, col4 = st.columns(2)
    fig = px.bar(prod_qty.head(n).sort_values().reset_index(), x="Quantity", y="Description",
                 orientation="h", title=f"Best Selling Products (Top {n} by Quantity)",
                 color_discrete_sequence=[SAGE])
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col3.plotly_chart(fig, width="stretch")

    least = prod_qty[prod_qty.index.isin(qualifying)].sort_values().head(n)
    fig = px.bar(least.reset_index(), x="Quantity", y="Description", orientation="h",
                 title=f"Least Selling Products (min. {min_txn} transactions)",
                 color_discrete_sequence=[CORAL])
    fig.update_layout(template=PLOTLY_TEMPLATE)
    col4.plotly_chart(fig, width="stretch")

    fig = px.bar(prod_txn.sort_values(ascending=False).head(n).sort_values().reset_index(),
                 x="Invoice", y="Description", orientation="h",
                 title=f"Number of Transactions per Product (Top {n})",
                 color_discrete_sequence=[AMBER])
    fig.update_layout(template=PLOTLY_TEMPLATE, xaxis_title="Number of Transactions")
    st.plotly_chart(fig, width="stretch")

    fig = px.histogram(prod_qty.reset_index(), x="Quantity", nbins=60,
                        title="Quantity Sold by Product (Distribution, trimmed to 95th percentile)",
                        color_discrete_sequence=[SLATE_TEAL])
    fig.update_xaxes(range=[0, prod_qty.quantile(0.95)])
    fig.update_layout(template=PLOTLY_TEMPLATE, yaxis_title="Number of Products")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Top 20 Products — Revenue vs Quantity")
    top20 = sales.groupby("Description").agg(Revenue=("Revenue", "sum"), Quantity=("Quantity", "sum")) \
        .sort_values("Revenue", ascending=False).head(20).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=top20["Description"], y=top20["Revenue"], name="Revenue (£)", marker_color=NAVY),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=top20["Description"], y=top20["Quantity"], name="Quantity Sold",
                              mode="lines+markers", line=dict(color=AMBER, width=3)), secondary_y=True)
    fig.update_layout(template=PLOTLY_TEMPLATE, xaxis_tickangle=-45, height=480)
    fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
    fig.update_yaxes(title_text="Quantity Sold", secondary_y=True)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Pareto Chart — Revenue Concentration (80/20 Analysis)")
    prod_rev_sorted = prod_rev.sort_values(ascending=False).reset_index()
    prod_rev_sorted["CumulativePct"] = prod_rev_sorted["Revenue"].cumsum() / prod_rev_sorted["Revenue"].sum() * 100
    prod_rev_sorted["Rank"] = range(1, len(prod_rev_sorted) + 1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=prod_rev_sorted["Rank"], y=prod_rev_sorted["Revenue"], name="Revenue",
                          marker_color=SLATE_TEAL), secondary_y=False)
    fig.add_trace(go.Scatter(x=prod_rev_sorted["Rank"], y=prod_rev_sorted["CumulativePct"],
                              name="Cumulative %", mode="lines", line=dict(color=CORAL, width=3)),
                  secondary_y=True)
    fig.add_hline(y=80, line_dash="dash", line_color=AMBER, secondary_y=True,
                  annotation_text="80% threshold")
    fig.update_layout(template=PLOTLY_TEMPLATE, height=450)
    fig.update_xaxes(title_text="Products, ranked by revenue")
    fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative % of Revenue", range=[0, 100], secondary_y=True)
    st.plotly_chart(fig, width="stretch")

    n_for_80 = (prod_rev_sorted["CumulativePct"] <= 80).sum() + 1
    st.info(f"**{n_for_80} of {len(prod_rev_sorted)} products ({n_for_80/len(prod_rev_sorted):.1%} of the "
            f"filtered catalog) generate 80% of revenue** under the current filters.")

# ---- ANOMALIES TAB ----
with tab_anomalies:
    cancel_value = cancels["Revenue"].sum()
    cancel_orders = cancels["Invoice"].nunique()

    c1, c2, c3 = st.columns(3)
    c1.metric("Cancelled Orders", f"{cancel_orders:,}")
    c2.metric("Cancellation Value", f"£{cancel_value:,.2f}")
    c3.metric("Cancellation % of Gross Revenue",
              f"{abs(cancel_value)/total_revenue:.2%}" if total_revenue else "N/A")

    if not cancels.empty:
        cancel_by_month = cancels.groupby("MonthPeriod")["Revenue"].sum().reset_index().sort_values("MonthPeriod")
        fig = px.bar(cancel_by_month, x="MonthPeriod", y="Revenue", title="Cancellation Value by Month",
                     color_discrete_sequence=[CORAL])
        fig.update_layout(template=PLOTLY_TEMPLATE, yaxis_title="Cancellation Value (£, negative)")
        st.plotly_chart(fig, width="stretch")

        col1, col2 = st.columns(2)
        cancel_by_country = cancels.groupby("Country")["Revenue"].sum().sort_values().head(10)
        fig = px.bar(cancel_by_country.reset_index(), x="Revenue", y="Country", orientation="h",
                     title="Top 10 Countries by Cancellation Value", color_discrete_sequence=[CORAL])
        fig.update_layout(template=PLOTLY_TEMPLATE)
        col1.plotly_chart(fig, width="stretch")

        cancel_by_product = cancels.groupby("Description")["Quantity"].sum().sort_values().head(10)
        fig = px.bar(cancel_by_product.reset_index(), x="Quantity", y="Description", orientation="h",
                     title="Top 10 Most-Cancelled Products (by Quantity)", color_discrete_sequence=[CORAL])
        fig.update_layout(template=PLOTLY_TEMPLATE)
        col2.plotly_chart(fig, width="stretch")

        st.caption(
            "⚠️ Two known bulk single-customer cancellations (StockCode 23843 and 23166) can dominate "
            "this view when the date range/filters include them — cross-check against the static report's "
            "Anomalies section before drawing inventory conclusions."
        )
    else:
        st.info("No cancellations in the current filter selection.")

    with st.expander("Data quality notes"):
        st.markdown("""
        - **22.8%** of all rows have no Customer ID (guest-style transactions) — excluded from
          customer-level metrics (Unique Customers, AOV-by-customer) but included in revenue/order KPIs.
        - Non-merchandise line items (postage, bank charges, samples, test rows) are excluded from
          every product-level chart on this dashboard.
        - The "Include cancellations" / "All record types" sidebar toggle lets you inspect raw
          anomalies directly instead of only the cleaned valid-sale view.
        """)
