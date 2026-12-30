
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

from pathlib import Path
from io import BytesIO
from streamlit_autorefresh import st_autorefresh

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# PAGE SETTINGS
st.set_page_config(
    page_title="Advanced Stock Market Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("Advanced Stock Market Analysis Dashboard")
st.write("Live Price | Technical Analysis | Random Forest Prediction")


# AUTO REFRESH - EVERY 5 MINUTES
st_autorefresh(interval=300000, key="market_refresh")


# FILE PATHS
BASE_DIR = Path(__file__).resolve().parent.parent

encoded_path = BASE_DIR / "data" / "encoded_stock_market_dataset.csv"
original_path = BASE_DIR / "data" / "Data.csv"


# MODEL FEATURES
features = [
    "open", "high", "low", "close", "volume",
    "Year", "Month", "Day", "DayOfWeek",
    "Price_Range", "Open_Close_Diff",
    "Daily_Return", "MA_5", "MA_10",
    "Previous_Close", "symbol"
]

target = "Next_Close"


# LOAD DATA
@st.cache_data
def load_data():
    data = pd.read_csv(encoded_path)
    data["date"] = pd.to_datetime(
        data["date"], errors="coerce", dayfirst=True
    )
    return data


@st.cache_data
def load_original_symbols():
    original = pd.read_csv(original_path)

    return sorted(
        original["symbol"].dropna().astype(str).unique().tolist()
    )


if not encoded_path.exists():
    st.error("Encoded dataset file not found!")
    st.stop()

if not original_path.exists():
    st.error("Original Data.csv file not found!")
    st.stop()


try:
    df = load_data()
    original_symbols = load_original_symbols()

except Exception as e:
    st.error(f"Dataset Error: {e}")
    st.stop()


# CHECK COLUMNS
required_columns = features + [target, "date"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing Columns: {missing_columns}")
    st.stop()


# CLEAN DATA
for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date"])


# STOCK SELECTION
stock_options = sorted(df["symbol"].dropna().unique().tolist())

if not stock_options:
    st.error("No stock symbols found!")
    st.stop()

selected_symbol = st.selectbox(
    "Select Stock",
    stock_options
)


# MAP ENCODED SYMBOL TO ORIGINAL NAME
default_ticker = ""

try:
    symbol_index = int(float(selected_symbol))

    if 0 <= symbol_index < len(original_symbols):
        default_ticker = original_symbols[symbol_index]

except (ValueError, TypeError):
    default_ticker = str(selected_symbol)


ticker_input = st.text_input(
    "NSE Ticker",
    value=(default_ticker + ".NS") if default_ticker else "",
    help="Examples: TCS.NS, RELIANCE.NS, INFY.NS"
)


# MULTIPLE STOCK WATCHLIST
st.subheader("Stock Watchlist")

watchlist = st.multiselect(
    "Select additional stocks to monitor",
    options=original_symbols,
    default=[]
)


# LIVE DATA FUNCTION
@st.cache_data(ttl=300)
def get_live_data(ticker):

    stock = yf.Ticker(ticker)

    intraday = stock.history(
        period="1d",
        interval="1m",
        auto_adjust=False
    )

    daily = stock.history(
        period="5d",
        interval="1d",
        auto_adjust=False
    )

    if daily.empty and intraday.empty:
        raise ValueError("Live market data not available.")

    if not intraday.empty:
        live_price = float(
            intraday["Close"].dropna().iloc[-1]
        )
        updated_time = intraday.index[-1]
    else:
        live_price = float(
            daily["Close"].dropna().iloc[-1]
        )
        updated_time = daily.index[-1]

    if daily.empty:
        today = None
        day_open = live_price
        day_high = live_price
        day_low = live_price
        day_volume = 0
        previous_close = live_price

    else:
        today = daily.iloc[-1]

        day_open = float(today["Open"])
        day_high = float(today["High"])
        day_low = float(today["Low"])
        day_volume = int(today["Volume"])

        if len(daily) >= 2:
            previous_close = float(daily["Close"].iloc[-2])
        else:
            previous_close = float(daily["Close"].iloc[-1])

    return {
        "price": live_price,
        "open": day_open,
        "high": day_high,
        "low": day_low,
        "volume": day_volume,
        "previous_close": previous_close,
        "updated_time": updated_time,
        "daily": daily
    }


# HISTORICAL CHART DATA
@st.cache_data(ttl=300)
def get_chart_data(ticker):

    data = yf.Ticker(ticker).history(
        period="3mo",
        interval="1d",
        auto_adjust=False
    )

    if data.empty:
        raise ValueError("Chart data not available.")

    return data


# TECHNICAL INDICATORS
def calculate_indicators(data):

    data = data.copy()

    close = data["Close"]

    data["MA_5"] = close.rolling(5).mean()
    data["MA_10"] = close.rolling(10).mean()

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    data["MACD"] = ema12 - ema26
    data["Signal"] = data["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    return data


# TRAIN RANDOM FOREST
def train_model(stock_data):

    stock_data = stock_data.sort_values("date").copy()

    training_data = stock_data.dropna(
        subset=features + [target]
    )

    if len(training_data) < 20:
        raise ValueError("Not enough training records!")

    split = int(len(training_data) * 0.8)

    X_train = training_data[features].iloc[:split]
    y_train = training_data[target].iloc[:split]

    X_test = training_data[features].iloc[split:]
    y_test = training_data[target].iloc[split:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    test_predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, test_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    r2 = r2_score(y_test, test_predictions)

    comparison = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": test_predictions
    })

    return model, mae, rmse, r2, comparison


# EXCEL REPORT
def create_excel_report(data):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        data.to_excel(
            writer,
            sheet_name="Stock Analysis",
            index=False
        )

    output.seek(0)

    return output


# MAIN ANALYSIS BUTTON
if st.button("Run Complete Stock Analysis"):

    try:

        if not ticker_input.strip():
            st.error("Enter a valid NSE ticker.")
            st.stop()

        stock_data = df[
            df["symbol"] == selected_symbol
        ].copy()

        stock_data = stock_data.sort_values("date")

        if stock_data.empty:
            st.error("Historical stock data not found.")
            st.stop()

        # FETCH LIVE DATA
        with st.spinner("Fetching live market data..."):

            live = get_live_data(
                ticker_input.strip().upper()
            )

        live_price = live["price"]
        previous_close = live["previous_close"]

        price_change = live_price - previous_close

        change_percent = (
            price_change / previous_close
        ) * 100 if previous_close != 0 else 0


        # LIVE MARKET DASHBOARD
        st.subheader("Live Market Information")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Live Price",
            f"₹{live_price:.2f}",
            f"{price_change:.2f} ({change_percent:.2f}%)"
        )

        col2.metric(
            "Today's High",
            f"₹{live['high']:.2f}"
        )

        col3.metric(
            "Today's Low",
            f"₹{live['low']:.2f}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Today's Open",
            f"₹{live['open']:.2f}"
        )

        col2.metric(
            "Today's Volume",
            f"{live['volume']:,}"
        )

        st.caption(
            f"Last data timestamp: {live['updated_time']}"
        )


        # MARKET TREND
        st.subheader("Market Trend")

        if change_percent > 0:
            st.success("UP TREND")
        elif change_percent < 0:
            st.error("DOWN TREND")
        else:
            st.info("SIDEWAYS TREND")


        # TECHNICAL ANALYSIS
        st.subheader("Technical Indicators")

        chart_data = get_chart_data(
            ticker_input.strip().upper()
        )

        indicator_data = calculate_indicators(chart_data)

        latest_indicator = indicator_data.dropna().iloc[-1]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "RSI",
            f"{latest_indicator['RSI']:.2f}"
        )

        col2.metric(
            "MACD",
            f"{latest_indicator['MACD']:.2f}"
        )

        col3.metric(
            "MA 5",
            f"₹{latest_indicator['MA_5']:.2f}"
        )

        if latest_indicator["RSI"] > 70:
            st.warning("RSI indicates an overbought condition.")
        elif latest_indicator["RSI"] < 30:
            st.info("RSI indicates an oversold condition.")
        else:
            st.write("RSI is between 30 and 70.")

        if latest_indicator["MACD"] > latest_indicator["Signal"]:
            st.write("MACD: Positive crossover indication.")
        else:
            st.write("MACD: Negative crossover indication.")


        # CANDLESTICK CHART
        st.subheader("Candlestick Chart")

        fig = go.Figure(data=[
            go.Candlestick(
                x=chart_data.index,
                open=chart_data["Open"],
                high=chart_data["High"],
                low=chart_data["Low"],
                close=chart_data["Close"],
                name="Stock Price"
            )
        ])

        fig.update_layout(
            title="Stock Price Movement",
            xaxis_title="Date",
            yaxis_title="Price",
            xaxis_rangeslider_visible=False
        )

        st.plotly_chart(fig, use_container_width=True)


        # MOVING AVERAGE CHART
        st.subheader("Moving Average Analysis")

        ma_fig = go.Figure()

        ma_fig.add_trace(go.Scatter(
            x=indicator_data.index,
            y=indicator_data["Close"],
            name="Closing Price"
        ))

        ma_fig.add_trace(go.Scatter(
            x=indicator_data.index,
            y=indicator_data["MA_5"],
            name="MA 5"
        ))

        ma_fig.add_trace(go.Scatter(
            x=indicator_data.index,
            y=indicator_data["MA_10"],
            name="MA 10"
        ))

        st.plotly_chart(
            ma_fig,
            use_container_width=True
        )


        # RSI CHART
        st.subheader("RSI Analysis")

        rsi_fig = go.Figure()

        rsi_fig.add_trace(go.Scatter(
            x=indicator_data.index,
            y=indicator_data["RSI"],
            name="RSI"
        ))

        rsi_fig.add_hline(y=70, line_dash="dash")
        rsi_fig.add_hline(y=30, line_dash="dash")

        rsi_fig.update_layout(
            yaxis_title="RSI",
            xaxis_title="Date"
        )

        st.plotly_chart(
            rsi_fig,
            use_container_width=True
        )


        # MACD CHART
        st.subheader("MACD Analysis")

        macd_fig = go.Figure()

        macd_fig.add_trace(go.Scatter(
            x=indicator_data.index,
            y=indicator_data["MACD"],
            name="MACD"
        ))

        macd_fig.add_trace(go.Scatter(
            x=indicator_data.index,
            y=indicator_data["Signal"],
            name="Signal"
        ))

        st.plotly_chart(
            macd_fig,
            use_container_width=True
        )


        # RANDOM FOREST MODEL
        st.subheader("Next Day Stock Price Prediction")

        with st.spinner("Training Random Forest Model..."):

            model, mae, rmse, r2, comparison = train_model(
                stock_data
            )

        st.success("Model Training Completed!")


        # PREPARE LIVE FEATURES
        prediction_data = stock_data.dropna(
            subset=features
        )

        if prediction_data.empty:
            st.error("No valid prediction records.")
            st.stop()

        latest = prediction_data.iloc[-1].copy()

        latest["open"] = live["open"]
        latest["high"] = live["high"]
        latest["low"] = live["low"]
        latest["close"] = live_price
        latest["volume"] = live["volume"]

        latest["Price_Range"] = (
            live["high"] - live["low"]
        )

        latest["Open_Close_Diff"] = (
            live["open"] - live_price
        )

        latest["Daily_Return"] = change_percent

        close_values = stock_data["close"].dropna().tolist()
        close_values.append(live_price)

        latest["MA_5"] = np.mean(close_values[-5:])
        latest["MA_10"] = np.mean(close_values[-10:])
        latest["Previous_Close"] = previous_close

        input_data = pd.DataFrame(
            [[latest[col] for col in features]],
            columns=features
        )

        predicted_price = float(
            model.predict(input_data)[0]
        )

        prediction_change = predicted_price - live_price

        prediction_percent = (
            prediction_change / live_price
        ) * 100 if live_price != 0 else 0

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Current Price",
            f"₹{live_price:.2f}"
        )

        col2.metric(
            "Predicted Next Day Price",
            f"₹{predicted_price:.2f}"
        )

        col3.metric(
            "Predicted Change",
            f"{prediction_percent:.2f}%"
        )

        if predicted_price > live_price:
            st.success("Predicted Trend: UP")
        elif predicted_price < live_price:
            st.error("Predicted Trend: DOWN")
        else:
            st.info("Predicted Trend: SIDEWAYS")


        # ACTUAL VS PREDICTED
        st.subheader("Actual vs Predicted Price")

        comparison_fig = go.Figure()

        comparison_fig.add_trace(go.Scatter(
            y=comparison["Actual Price"],
            name="Actual Price"
        ))

        comparison_fig.add_trace(go.Scatter(
            y=comparison["Predicted Price"],
            name="Predicted Price"
        ))

        comparison_fig.update_layout(
            xaxis_title="Test Records",
            yaxis_title="Price"
        )

        st.plotly_chart(
            comparison_fig,
            use_container_width=True
        )

        st.dataframe(
            comparison.tail(20),
            use_container_width=True
        )


        # MODEL EVALUATION
        st.subheader("Model Evaluation")

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{mae:.2f}")
        col2.metric("RMSE", f"{rmse:.2f}")
        col3.metric("R2 Score", f"{r2:.4f}")


        # HISTORICAL DATA
        st.subheader("Recent Historical Records")

        st.dataframe(
            stock_data[
                ["date", "open", "high", "low", "close", "volume"]
            ].tail(10),
            use_container_width=True
        )


        # EXCEL DOWNLOAD
        st.subheader("Download Stock Analysis Report")

        report_data = stock_data[
            ["date", "open", "high", "low", "close", "volume"]
        ].tail(100).copy()

        report_data["Predicted_Next_Close"] = np.nan

        report_data.loc[
            report_data.index[-1],
            "Predicted_Next_Close"
        ] = predicted_price

        excel_file = create_excel_report(report_data)

        st.download_button(
            label="Download Excel Report",
            data=excel_file,
            file_name="Stock_Market_Analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


        # WATCHLIST LIVE PRICES
        if watchlist:

            st.subheader("Multiple Stock Watchlist")

            watchlist_rows = []

            for symbol_name in watchlist:

                try:
                    watch_ticker = symbol_name + ".NS"
                    watch_data = get_live_data(watch_ticker)

                    watch_change = (
                        watch_data["price"]
                        - watch_data["previous_close"]
                    )

                    watch_percent = (
                        watch_change / watch_data["previous_close"]
                    ) * 100 if watch_data["previous_close"] != 0 else 0

                    watchlist_rows.append({
                        "Stock": symbol_name,
                        "Live Price": watch_data["price"],
                        "Change": watch_change,
                        "Change %": watch_percent
                    })

                except Exception:
                    watchlist_rows.append({
                        "Stock": symbol_name,
                        "Live Price": "Unavailable",
                        "Change": "-",
                        "Change %": "-"
                    })

            st.dataframe(
                pd.DataFrame(watchlist_rows),
                use_container_width=True
            )


    except Exception as e:
        st.error(f"Analysis Error: {e}")


st.caption(
    "Market data availability depends on the data provider. "
    "Auto refresh does not guarantee real-time exchange data. "
    "Predictions and indicators are educational estimates, not trading advice."
)
