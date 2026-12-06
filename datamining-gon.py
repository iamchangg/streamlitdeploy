#!/usr/bin/env python
# coding: utf-8

# In[1]:


# cài thư viện (chỉ cần chạy 1 lần)
get_ipython().run_line_magic('pip', 'install yfinance pandas numpy matplotlib TA-Lib mplfinance streamlit plotly requests lxml')


# In[2]:


# khai báo thư viện
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import talib
import mplfinance as mpf

plt.rcParams["figure.figsize"] = (10, 6.5)

# thông số chung
TICKER = "AAPL"                       # mã cổ phiếu
START = "2020-01-01"                  # ngày bắt đầu
END = None                            # None = đến ngày mới nhất
N_VE = 250                            # số phiên gần nhất để vẽ chỉ báo

RAW_FILE = f"{TICKER}_raw.csv"        # dữ liệu thô
CLEAN_FILE = f"{TICKER}_clean.csv"    # dữ liệu sạch


# ## Phần 1: Làm sạch dữ liệu

# In[3]:


# tải dữ liệu giá
df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
if df.empty:
    raise ValueError(f"Không tải được dữ liệu cho mã {TICKER}")

# bỏ tầng tên cột thứ 2 (nếu có)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df.index.name = "Date"

# lưu dữ liệu thô
df.to_csv(RAW_FILE)
df.head()


# In[4]:


# giữ các cột cần dùng, sắp xếp theo ngày
df = df[["Open", "High", "Low", "Close", "Volume"]].sort_index()

# xử lý giá trị thiếu: điền bằng ngày trước, còn trống thì bỏ
print("Số ô thiếu:", df.isna().sum().sum())
df = df.ffill().dropna()

# bỏ ngày bị trùng
print("Số ngày trùng:", df.index.duplicated().sum())
df = df[~df.index.duplicated(keep="first")]


# In[5]:


# kiểm tra giá bất thường (mong đợi bằng 0)
pd.Series({
    "Giá <= 0": (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum(),
    "High < Low": (df["High"] < df["Low"]).sum(),
    "High thấp hơn Open/Close": (df["High"] < df[["Open", "Close"]].max(axis=1)).sum(),
    "Low cao hơn Open/Close": (df["Low"] > df[["Open", "Close"]].min(axis=1)).sum(),
    "Volume = 0": (df["Volume"] == 0).sum(),
})


# In[6]:


# xem thống kê và lưu dữ liệu sạch
print("Số dòng:", len(df), "| Từ", df.index.min().date(), "đến", df.index.max().date())
df.to_csv(CLEAN_FILE)
df.describe().round(2)


# ## Phần 2: Tính chỉ báo

# In[7]:


# đọc dữ liệu sạch
df = pd.read_csv(CLEAN_FILE, index_col=0, parse_dates=True)


# In[8]:


# tính SMA 20 và vẽ
df["sma_20"] = talib.SMA(df["Close"], timeperiod=20)

df[["Close", "sma_20"]].plot(title="20-day Simple Moving Average (SMA)")
plt.show()


# In[10]:


# tính Bollinger Bands
df["bb_up"], df["bb_mid"], df["bb_low"] = talib.BBANDS(
    df["Close"], timeperiod=20, nbdevup=2, nbdevdn=2
)

# vẽ Bollinger Bands
d = df.tail(N_VE)
fig, ax = plt.subplots()
d[["Close", "bb_up", "bb_mid", "bb_low"]].plot(ax=ax, title="Bollinger Bands")
ax.fill_between(d.index, d["bb_low"], d["bb_up"], color="gray", alpha=.4)
plt.show()


# In[9]:


# tính RSI
df["rsi"] = talib.RSI(df["Close"], timeperiod=14)

# vẽ RSI với ngưỡng 30 và 70
d = df.tail(N_VE)
fig, ax = plt.subplots()
d["rsi"].plot(ax=ax, title="Relative Strength Index (RSI)")
ax.hlines(y=[30, 70], xmin=d.index.min(), xmax=d.index.max(), color="red")
plt.show()


# In[12]:


# tính MACD
df["macd"], df["macdsignal"], df["macdhist"] = talib.MACD(
    df["Close"], fastperiod=12, slowperiod=26, signalperiod=9
)

# vẽ MACD
d = df.tail(N_VE)
fig, ax = plt.subplots(2, 1, sharex=True)
d[["macd", "macdsignal"]].plot(ax=ax[0], title="Moving Average Convergence Divergence (MACD)")
ax[1].bar(d.index, d["macdhist"], label="macd_hist")
ax[1].legend()
plt.show()


# In[10]:


# lưu kết quả chỉ báo
df.to_csv(f"{TICKER}_indicators_talib.csv")


# ## Phần 3: Mẫu nến

# In[11]:


# đọc dữ liệu sạch
df = pd.read_csv(CLEAN_FILE, index_col=0, parse_dates=True)

# nhận dạng mẫu nến: 100 = tăng/có mẫu, -100 = giảm, 0 = không có
ohlc = (df["Open"], df["High"], df["Low"], df["Close"])
df["doji"] = talib.CDLDOJI(*ohlc)            # tìm nến Doji
df["hammer"] = talib.CDLHAMMER(*ohlc)        # tìm nến Hammer
df["engulfing"] = talib.CDLENGULFING(*ohlc)  # tìm nến nhấn chìm


# In[12]:


# đếm số lần xuất hiện
print("Doji:", (df["doji"] != 0).sum())
print("Hammer:", (df["hammer"] != 0).sum())
print("Bullish engulfing:", (df["engulfing"] == 100).sum())
print("Bearish engulfing:", (df["engulfing"] == -100).sum())

# lưu kết quả mẫu nến
df.to_csv(f"{TICKER}_patterns.csv")


# In[13]:


# vẽ nến 40 phiên gần nhất
d = df.tail(40)

# lấy vị trí đánh dấu mẫu nến
def marks(cond, y):
    return y.where(cond)

# chọn ký hiệu, màu cho từng mẫu
styles = [
    (marks(d["doji"] != 0, d["High"] * 1.01), "D", "orange"),
    (marks(d["hammer"] != 0, d["Low"] * 0.99), "^", "green"),
    (marks(d["engulfing"] == 100, d["Low"] * 0.99), "*", "blue"),
    (marks(d["engulfing"] == -100, d["High"] * 1.01), "v", "red"),
]
apds = [mpf.make_addplot(s, type="scatter", marker=m, markersize=100, color=c)
        for s, m, c in styles if s.notna().any()]  # bỏ mẫu không xuất hiện

# vẽ và lưu hình
fig, axes = mpf.plot(d, type="candle", volume=True, addplot=apds,
                     title=f"{TICKER} - Mau hinh nen", figsize=(12, 6), returnfig=True)
fig.savefig(f"{TICKER}_patterns.png", dpi=200, bbox_inches="tight")


# ## Phần 4: Làm web

# In[14]:


get_ipython().run_cell_magic('writefile', 'app.py', 'import datetime\nfrom io import StringIO\n\nimport pandas as pd\nimport plotly.graph_objects as go\nimport requests\nimport streamlit as st\nimport yfinance as yf\nfrom plotly.subplots import make_subplots\n\n\n# lấy danh sách cổ phiếu S&P 500 từ Wikipedia\n@st.cache_data\ndef get_sp500_components():\n    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"\n    # thêm headers để tránh lỗi 403\n    headers = {"User-Agent": "Mozilla/5.0"}\n    html = requests.get(url, headers=headers).text\n    df = pd.read_html(StringIO(html))[0]\n\n    tickers = df["Symbol"].to_list()\n    tickers_companies_dict = dict(zip(df["Symbol"], df["Security"]))\n\n    return tickers, tickers_companies_dict\n\n\n# tải dữ liệu giá cổ phiếu\n@st.cache_data\ndef load_data(symbol, start, end):\n    symbol = symbol.replace(".", "-")  # BRK.B -> BRK-B (cách viết của Yahoo)\n    df = yf.download(symbol, start=start, end=end, auto_adjust=True)\n\n    # bỏ tầng tên cột thứ 2\n    if isinstance(df.columns, pd.MultiIndex):\n        df.columns = df.columns.get_level_values(0)\n\n    return df\n\n\n# chuyển bảng thành CSV\n@st.cache_data\ndef convert_df_to_csv(df):\n    return df.to_csv().encode("utf-8")\n\n\n# chọn mã cổ phiếu và thời gian\nst.sidebar.header("Stock Parameters")\n\navailable_tickers, tickers_companies_dict = get_sp500_components()\n\nticker = st.sidebar.selectbox(\n    "Ticker",\n    available_tickers,\n    format_func=lambda x: f"{x} - {tickers_companies_dict[x]}"\n)\n\nstart_date = st.sidebar.date_input(\n    "Start date",\n    datetime.date(2019, 1, 1)\n)\n\nend_date = st.sidebar.date_input(\n    "End date",\n    datetime.date.today()\n)\n\nif start_date > end_date:\n    st.sidebar.error("The end date must fall after the start date")\n    st.stop()\n\n\n# tùy chỉnh chỉ báo\nst.sidebar.header("Technical Analysis Parameters")\n\nvolume_flag = st.sidebar.checkbox(label="Add volume", value=True)\n\n\n# thông số SMA\nexp_sma = st.sidebar.expander("SMA")\n\nsma_flag = exp_sma.checkbox(label="Add SMA", value=True)\n\nsma_periods = exp_sma.number_input(\n    label="SMA Periods",\n    min_value=1,\n    max_value=50,\n    value=20,\n    step=1\n)\n\n\n# thông số Bollinger Bands\nexp_bb = st.sidebar.expander("Bollinger Bands")\n\nbb_flag = exp_bb.checkbox(label="Add Bollinger Bands")\n\nbb_periods = exp_bb.number_input(\n    label="BB Periods",\n    min_value=1,\n    max_value=50,\n    value=20,\n    step=1\n)\n\nbb_std = exp_bb.number_input(\n    label="# of standard deviations",\n    min_value=1,\n    max_value=4,\n    value=2,\n    step=1\n)\n\n\n# thông số RSI\nexp_rsi = st.sidebar.expander("Relative Strength Index")\n\nrsi_flag = exp_rsi.checkbox(label="Add RSI")\n\nrsi_periods = exp_rsi.number_input(\n    label="RSI Periods",\n    min_value=1,\n    max_value=50,\n    value=20,\n    step=1\n)\n\nrsi_upper = exp_rsi.number_input(\n    label="RSI Upper",\n    min_value=50,\n    max_value=90,\n    value=70,\n    step=1\n)\n\nrsi_lower = exp_rsi.number_input(\n    label="RSI Lower",\n    min_value=10,\n    max_value=50,\n    value=30,\n    step=1\n)\n\n\n# tiêu đề và hướng dẫn\nst.title("A simple web app for technical analysis")\n\nst.write("""\n### User manual\n* You can select any of the companies that is a component of the S&P index\n* You can select the time period of your interest\n* You can download the selected data as a CSV file\n* You can add the following Technical Indicators to the plot: Simple Moving Average, Bollinger Bands, Relative Strength Index\n* You can experiment with different parameters of the indicators\n""")\n\n\n# tải dữ liệu\ndf = load_data(ticker, start_date, end_date)\n\n\n# kiểm tra dữ liệu và hiển thị\nif not df.empty and start_date <= end_date:\n\n    data_exp = st.expander("Preview data")\n\n    available_cols = df.columns.tolist()\n\n    columns_to_show = data_exp.multiselect(\n        "Columns",\n        available_cols,\n        default=available_cols\n    )\n\n    data_exp.dataframe(df[columns_to_show])\n\n    csv_file = convert_df_to_csv(df[columns_to_show])\n\n    data_exp.download_button(\n        label="Download selected as CSV",\n        data=csv_file,\n        file_name=f"{ticker}_stock_prices.csv",\n        mime="text/csv"\n    )\n\n    # hiện tên công ty và giá đóng cửa mới nhất\n    st.subheader(f"{tickers_companies_dict[ticker]} ({ticker})")\n    st.metric("Latest close", f"${df[\'Close\'].iloc[-1]:,.2f}")\n\n    # lấy giá đóng cửa\n    close = df["Close"]\n\n    # tính SMA\n    sma = close.rolling(int(sma_periods)).mean()\n\n    # tính Bollinger Bands\n    bb_mid = close.rolling(int(bb_periods)).mean()\n    bb_dev = close.rolling(int(bb_periods)).std()\n    bb_upper = bb_mid + bb_std * bb_dev\n    bb_lower = bb_mid - bb_std * bb_dev\n\n    # tính RSI\n    delta = close.diff()\n    gain = delta.clip(lower=0)\n    loss = -delta.clip(upper=0)\n    avg_gain = gain.ewm(alpha=1 / rsi_periods, adjust=False).mean()\n    avg_loss = loss.ewm(alpha=1 / rsi_periods, adjust=False).mean()\n    rsi = 100 - 100 / (1 + avg_gain / avg_loss)\n\n    # tạo khung biểu đồ\n    title_str = f"{tickers_companies_dict[ticker]}\'s stock price"\n\n    # số hàng = giá + volume + RSI\n    rows = 1 + int(volume_flag) + int(rsi_flag)\n    heights = [0.6] + [0.4 / (rows - 1)] * (rows - 1) if rows > 1 else [1]\n\n    fig = make_subplots(\n        rows=rows, cols=1,\n        shared_xaxes=True,\n        row_heights=heights,\n        vertical_spacing=0.03\n    )\n\n    # vẽ biểu đồ nến\n    fig.add_trace(\n        go.Candlestick(\n            x=df.index,\n            open=df["Open"],\n            high=df["High"],\n            low=df["Low"],\n            close=df["Close"],\n            name="Price",\n            increasing_line_color="#E88BAF",  # nến tăng: hồng\n            decreasing_line_color="#A58AC7"   # nến giảm: tím\n        ),\n        row=1, col=1\n    )\n\n    # vẽ SMA\n    if sma_flag:\n        fig.add_trace(\n            go.Scatter(x=df.index, y=sma, name=f"SMA {sma_periods}"),\n            row=1, col=1\n        )\n\n    # vẽ Bollinger Bands\n    if bb_flag:\n        fig.add_trace(\n            go.Scatter(x=df.index, y=bb_upper, name="BB upper",\n                       line=dict(dash="dot")),\n            row=1, col=1\n        )\n        fig.add_trace(\n            go.Scatter(x=df.index, y=bb_lower, name="BB lower",\n                       line=dict(dash="dot")),\n            row=1, col=1\n        )\n\n    current_row = 2\n\n    # vẽ volume\n    if volume_flag:\n        fig.add_trace(\n            go.Bar(x=df.index, y=df["Volume"], name="Volume"),\n            row=current_row, col=1\n        )\n        current_row += 1\n\n    # vẽ RSI\n    if rsi_flag:\n        fig.add_trace(\n            go.Scatter(x=df.index, y=rsi, name="RSI"),\n            row=current_row, col=1\n        )\n        fig.add_hline(y=rsi_upper, line_dash="dash", row=current_row, col=1)\n        fig.add_hline(y=rsi_lower, line_dash="dash", row=current_row, col=1)\n\n    # chỉnh giao diện và hiển thị\n    fig.update_layout(\n        title=title_str,\n        height=500 + 200 * (rows - 1),\n        xaxis_rangeslider_visible=False,\n        hovermode="x unified",\n        colorway=["#E88BAF", "#A58AC7", "#82B99B", "#F4B183"],  # màu các đường\n        plot_bgcolor="#FFF7FA"\n    )\n\n    st.plotly_chart(fig, width="stretch")\n\n    st.caption("Data source: Yahoo Finance. For learning purposes only, not financial advice.")\n\nelse:\n    st.error("No data available or invalid date range.")\n')


# In[ ]:


# chạy web (bấm nút dừng ô này để tắt)
get_ipython().system('streamlit run app.py')


# In[ ]:




