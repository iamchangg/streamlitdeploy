import datetime
from io import StringIO

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots


# lấy danh sách cổ phiếu S&P 500 từ Wikipedia
@st.cache_data
def get_sp500_components():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    # thêm headers để tránh lỗi 403
    headers = {"User-Agent": "Mozilla/5.0"}
    html = requests.get(url, headers=headers).text
    df = pd.read_html(StringIO(html))[0]

    tickers = df["Symbol"].to_list()
    tickers_companies_dict = dict(zip(df["Symbol"], df["Security"]))

    return tickers, tickers_companies_dict


# tải dữ liệu giá cổ phiếu
@st.cache_data
def load_data(symbol, start, end):
    symbol = symbol.replace(".", "-")  # BRK.B -> BRK-B (cách viết của Yahoo)
    df = yf.download(symbol, start=start, end=end, auto_adjust=True)

    # bỏ tầng tên cột thứ 2
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


# chuyển bảng thành CSV
@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv().encode("utf-8")


# chọn mã cổ phiếu và thời gian
st.sidebar.header("Stock Parameters")

available_tickers, tickers_companies_dict = get_sp500_components()

ticker = st.sidebar.selectbox(
    "Ticker",
    available_tickers,
    format_func=lambda x: f"{x} - {tickers_companies_dict[x]}"
)

start_date = st.sidebar.date_input(
    "Start date",
    datetime.date(2019, 1, 1)
)

end_date = st.sidebar.date_input(
    "End date",
    datetime.date.today()
)

if start_date > end_date:
    st.sidebar.error("The end date must fall after the start date")
    st.stop()


# tùy chỉnh chỉ báo
st.sidebar.header("Technical Analysis Parameters")

volume_flag = st.sidebar.checkbox(label="Add volume", value=True)


# thông số SMA
exp_sma = st.sidebar.expander("SMA")

sma_flag = exp_sma.checkbox(label="Add SMA", value=True)

sma_periods = exp_sma.number_input(
    label="SMA Periods",
    min_value=1,
    max_value=50,
    value=20,
    step=1
)


# thông số Bollinger Bands
exp_bb = st.sidebar.expander("Bollinger Bands")

bb_flag = exp_bb.checkbox(label="Add Bollinger Bands")

bb_periods = exp_bb.number_input(
    label="BB Periods",
    min_value=1,
    max_value=50,
    value=20,
    step=1
)

bb_std = exp_bb.number_input(
    label="# of standard deviations",
    min_value=1,
    max_value=4,
    value=2,
    step=1
)


# thông số RSI
exp_rsi = st.sidebar.expander("Relative Strength Index")

rsi_flag = exp_rsi.checkbox(label="Add RSI")

rsi_periods = exp_rsi.number_input(
    label="RSI Periods",
    min_value=1,
    max_value=50,
    value=20,
    step=1
)

rsi_upper = exp_rsi.number_input(
    label="RSI Upper",
    min_value=50,
    max_value=90,
    value=70,
    step=1
)

rsi_lower = exp_rsi.number_input(
    label="RSI Lower",
    min_value=10,
    max_value=50,
    value=30,
    step=1
)


# tiêu đề và hướng dẫn
st.title("A simple web app for technical analysis")

st.write("""
### User manual
* You can select any of the companies that is a component of the S&P index
* You can select the time period of your interest
* You can download the selected data as a CSV file
* You can add the following Technical Indicators to the plot: Simple Moving Average, Bollinger Bands, Relative Strength Index
* You can experiment with different parameters of the indicators
""")


# tải dữ liệu
df = load_data(ticker, start_date, end_date)


# kiểm tra dữ liệu và hiển thị
if not df.empty and start_date <= end_date:

    data_exp = st.expander("Preview data")

    available_cols = df.columns.tolist()

    columns_to_show = data_exp.multiselect(
        "Columns",
        available_cols,
        default=available_cols
    )

    data_exp.dataframe(df[columns_to_show])

    csv_file = convert_df_to_csv(df[columns_to_show])

    data_exp.download_button(
        label="Download selected as CSV",
        data=csv_file,
        file_name=f"{ticker}_stock_prices.csv",
        mime="text/csv"
    )

    # hiện tên công ty và giá đóng cửa mới nhất
    st.subheader(f"{tickers_companies_dict[ticker]} ({ticker})")
    st.metric("Latest close", f"${df['Close'].iloc[-1]:,.2f}")

    # lấy giá đóng cửa
    close = df["Close"]

    # tính SMA
    sma = close.rolling(int(sma_periods)).mean()

    # tính Bollinger Bands
    bb_mid = close.rolling(int(bb_periods)).mean()
    bb_dev = close.rolling(int(bb_periods)).std()
    bb_upper = bb_mid + bb_std * bb_dev
    bb_lower = bb_mid - bb_std * bb_dev

    # tính RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / rsi_periods, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_periods, adjust=False).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)

    # tạo khung biểu đồ
    title_str = f"{tickers_companies_dict[ticker]}'s stock price"

    # số hàng = giá + volume + RSI
    rows = 1 + int(volume_flag) + int(rsi_flag)
    heights = [0.6] + [0.4 / (rows - 1)] * (rows - 1) if rows > 1 else [1]

    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=True,
        row_heights=heights,
        vertical_spacing=0.03
    )

    # vẽ biểu đồ nến
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color="#E88BAF",  # nến tăng: hồng
            decreasing_line_color="#A58AC7"   # nến giảm: tím
        ),
        row=1, col=1
    )

    # vẽ SMA
    if sma_flag:
        fig.add_trace(
            go.Scatter(x=df.index, y=sma, name=f"SMA {sma_periods}"),
            row=1, col=1
        )

    # vẽ Bollinger Bands
    if bb_flag:
        fig.add_trace(
            go.Scatter(x=df.index, y=bb_upper, name="BB upper",
                       line=dict(dash="dot")),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=bb_lower, name="BB lower",
                       line=dict(dash="dot")),
            row=1, col=1
        )

    current_row = 2

    # vẽ volume
    if volume_flag:
        fig.add_trace(
            go.Bar(x=df.index, y=df["Volume"], name="Volume"),
            row=current_row, col=1
        )
        current_row += 1

    # vẽ RSI
    if rsi_flag:
        fig.add_trace(
            go.Scatter(x=df.index, y=rsi, name="RSI"),
            row=current_row, col=1
        )
        fig.add_hline(y=rsi_upper, line_dash="dash", row=current_row, col=1)
        fig.add_hline(y=rsi_lower, line_dash="dash", row=current_row, col=1)

    # chỉnh giao diện và hiển thị
    fig.update_layout(
        title=title_str,
        height=500 + 200 * (rows - 1),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        colorway=["#E88BAF", "#A58AC7", "#82B99B", "#F4B183"],  # màu các đường
        plot_bgcolor="#FFF7FA"
    )

    st.plotly_chart(fig, width="stretch")

    st.caption("Data source: Yahoo Finance. For learning purposes only, not financial advice.")

else:
    st.error("No data available or invalid date range.")
