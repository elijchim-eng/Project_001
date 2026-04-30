import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# 1. PAGE CONFIGURATION
st.set_page_config(page_title="PrimeMart Executive Dashboard", layout="wide")
st.title("🇳🇬 PrimeMart Nigeria Ltd: Executive Sales Dashboard")
st.markdown("---")

# 2. DATA LOADING
@st.cache_data
def load_data():
    # Update filename if your file has a different name
    df = pd.read_csv('PrimeMart_Nigeria_Sales_2023_2026.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month_Name'] = df['Date'].dt.month_name()
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("CSV File not found! Ensure 'PrimeMart_Nigeria_Sales_2023_2026.csv' is in the same folder.")
    st.stop()

# 3. SIDEBAR FILTERS
st.sidebar.header("Global Filters")
selected_regions = st.sidebar.multiselect("Region", options=df['Region'].unique(), default=df['Region'].unique())
selected_cats = st.sidebar.multiselect("Category", options=df['Category'].unique(), default=df['Category'].unique())

# Apply filters
filtered_df = df[(df['Region'].isin(selected_regions)) & (df['Category'].isin(selected_cats))]

# 4. TABS ORGANIZATION
tab1, tab2, tab3 = st.tabs(["📊 Performance Overview", "📈 Trends & Forecasting", "💡 Strategic Insights"])

with tab1:
    # --- Top Metrics ---
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Total Revenue", f"₦{filtered_df['Total_Revenue_NGN'].sum():,.0f}")
    kpi2.metric("Total Units Sold", f"{filtered_df['Units_Sold'].sum():,.0f}")
    kpi3.metric("Avg Transaction Value", f"₦{filtered_df['Total_Revenue_NGN'].mean():,.0f}")

    st.markdown("### Regional and Category Breakdown")
    col_a, col_b = st.columns(2)
    
    with col_a:
        # Regional Revenue
        fig_reg, ax_reg = plt.subplots()
        region_rev = filtered_df.groupby('Region')['Total_Revenue_NGN'].sum().sort_values(ascending=False)
        sns.barplot(x=region_rev.values, y=region_rev.index, palette='viridis', ax=ax_reg)
        ax_reg.set_title("Revenue by Region")
        st.pyplot(fig_reg)

    with col_b:
        # Category Revenue
        fig_cat, ax_cat = plt.subplots()
        cat_rev = filtered_df.groupby('Category')['Total_Revenue_NGN'].sum().sort_values(ascending=False)
        sns.barplot(x=cat_rev.values, y=cat_rev.index, palette='magma', ax=ax_cat)
        ax_cat.set_title("Revenue by Category")
        st.pyplot(fig_cat)

with tab2:
    st.markdown("### Monthly Sales Trend & 2026 Forecast")
    
    # Trend Chart
    trend_df = filtered_df.set_index('Date').resample('M')['Total_Revenue_NGN'].sum().reset_index()
    fig_trend, ax_trend = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=trend_df, x='Date', y='Total_Revenue_NGN', marker='o', ax=ax_trend)
    plt.xticks(rotation=45)
    st.pyplot(fig_trend)

    # Simple Linear Regression for Q3/Q4 2026
    st.markdown("---")
    st.subheader("Future Projections (Q3 & Q4 2026)")
    
    # (Simple forecasting logic included directly)
    past_data = df[df['Year'] < 2026].groupby(['Year', df['Date'].dt.quarter])['Total_Revenue_NGN'].sum().reset_index()
    past_data.columns = ['Year', 'Quarter', 'Revenue']
    
    pred_col1, pred_col2 = st.columns(2)
    for q in [3, 4]:
        q_data = past_data[past_data['Quarter'] == q]
        model = LinearRegression().fit(q_data[['Year']], q_data['Revenue'])
        prediction = model.predict([[2026]])[0]
        if q == 3: pred_col1.metric(f"Predicted Q3 2026 Revenue", f"₦{prediction:,.0f}")
        else: pred_col2.metric(f"Predicted Q4 2026 Revenue", f"₦{prediction:,.0f}")

with tab3:
    col_res, col_abc = st.columns(2)
    
    with col_res:
        st.subheader("Price Resilience")
        # Correlation logic
        res_data = filtered_df.groupby(['Category', 'Year', df['Date'].dt.month]).agg({'Unit_Price_NGN':'mean', 'Units_Sold':'sum'}).reset_index()
        corrs = []
        for c in res_data['Category'].unique():
            sub = res_data[res_data['Category'] == c]
            corrs.append({'Category': c, 'Correlation': sub['Unit_Price_NGN'].corr(sub['Units_Sold'])})
        
        fig_corr, ax_corr = plt.subplots()
        sns.heatmap(pd.DataFrame(corrs).set_index('Category'), annot=True, cmap='RdYlGn', ax=ax_corr)
        st.pyplot(fig_corr)
        st.caption("Positive = Resilient, Negative = Price Sensitive")

    with col_abc:
        st.subheader("Pareto (ABC) Analysis")
        # ABC Logic
        abc = filtered_df.groupby('Product')['Total_Revenue_NGN'].sum().sort_values(ascending=False).reset_index()
        abc['Cum_Pct'] = (abc['Total_Revenue_NGN'].cumsum() / abc['Total_Revenue_NGN'].sum()) * 100
        
        fig_abc, ax_abc = plt.subplots()
        ax_abc.bar(abc['Product'][:10], abc['Total_Revenue_NGN'][:10])
        plt.xticks(rotation=90)
        ax_abc2 = ax_abc.twinx()
        ax_abc2.plot(abc['Product'][:10], abc['Cum_Pct'][:10], color='red', marker='D')
        st.pyplot(fig_abc)
        st.caption("Showing Top 10 Products and their Cumulative Contribution")