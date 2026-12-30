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

st.set_page_config(page_title="Advanced Stock Market Dashboard", page_icon="📈", layout="wide")

st.markdown("""
<style>
div[data-testid="stMetric"]{background:#1E2130;border:1px solid #2E3440;padding:15px;border-radius:12px}
div[data-testid="stMetricValue"]{color:#00D4AA}
</style>
""", unsafe_allow_html=True)

st.title("📈 Advanced Stock Market Analysis Dashboard")
st.caption("Live Price  •  Technical Analysis  •  Random Forest Prediction")
st.divider()
st_autorefresh(interval=300000, key="market_refresh")

BASE_DIR = Path(__file__).resolve().parent.parent
encoded_path = BASE_DIR / "data" / "encoded_stock_market_dataset.csv"
original_path = BASE_DIR / "data" / "Data.csv"

features = ["open","high","low","close","volume","Year","Month","Day","DayOfWeek","Price_Range","Open_Close_Diff","Daily_Return","MA_5","MA_10","Previous_Close","symbol"]
target = "Next_Close"

@st.cache_data
def load_data():
    data = pd.read_csv(encoded_path)
    data["date"] = pd.to_datetime(data["date"], errors="coerce", dayfirst=True)
    return data

@st.cache_data
def load_original_symbols():
    original = pd.read_csv(original_path)
    return sorted(original["symbol"].dropna().astype(str).unique().tolist())

if not encoded_path.exists() or not original_path.exists():
    st.error("Dataset file not found!"); st.stop()

try:
    df = load_data(); original_symbols = load_original_symbols()
except Exception as e:
    st.error(f"Dataset Error: {e}"); st.stop()

for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.replace([np.inf,-np.inf], np.nan).dropna(subset=["date"])

with st.sidebar:
    st.header("⚙️ Controls")
    stock_options = sorted(df["symbol"].dropna().unique().tolist())
    selected_symbol = st.selectbox("Select Stock", stock_options)
    default_ticker = ""
    try:
        idx = int(float(selected_symbol))
        if 0 <= idx < len(original_symbols): default_ticker = original_symbols[idx]
    except: default_ticker = str(selected_symbol)
    ticker_input = st.text_input("NSE Ticker", value=(default_ticker+".NS") if default_ticker else "", help="TCS.NS, RELIANCE.NS")
    watchlist = st.multiselect("Stock Watchlist", original_symbols, default=[])
    run = st.button("🚀 Run Complete Analysis", use_container_width=True, type="primary")

@st.cache_data(ttl=300)
def get_live_data(ticker):
    stock = yf.Ticker(ticker)
    intraday = stock.history(period="1d", interval="1m", auto_adjust=False)
    daily = stock.history(period="5d", interval="1d", auto_adjust=False)
    if daily.empty and intraday.empty: raise ValueError("Live data not available")
    if not intraday.empty:
        live_price = float(intraday["Close"].dropna().iloc[-1]); updated = intraday.index[-1]
    else:
        live_price = float(daily["Close"].dropna().iloc[-1]); updated = daily.index[-1]
    if daily.empty:
        return {"price":live_price,"open":live_price,"high":live_price,"low":live_price,"volume":0,"previous_close":live_price,"updated_time":updated}
    today = daily.iloc[-1]
    prev = float(daily["Close"].iloc[-2]) if len(daily)>=2 else float(daily["Close"].iloc[-1])
    return {"price":live_price,"open":float(today["Open"]),"high":float(today["High"]),"low":float(today["Low"]),"volume":int(today["Volume"]),"previous_close":prev,"updated_time":updated}

@st.cache_data(ttl=300)
def get_chart_data(ticker):
    data = yf.Ticker(ticker).history(period="3mo", interval="1d", auto_adjust=False)
    if data.empty: raise ValueError("Chart data not available")
    return data

def calculate_indicators(data):
    data=data.copy(); close=data["Close"]
    data["MA_5"]=close.rolling(5).mean(); data["MA_10"]=close.rolling(10).mean()
    delta=close.diff(); gain=delta.clip(lower=0); loss=-delta.clip(upper=0)
    rs=gain.rolling(14).mean()/loss.rolling(14).mean().replace(0,np.nan)
    data["RSI"]=100-(100/(1+rs))
    ema12=close.ewm(span=12,adjust=False).mean(); ema26=close.ewm(span=26,adjust=False).mean()
    data["MACD"]=ema12-ema26; data["Signal"]=data["MACD"].ewm(span=9,adjust=False).mean()
    return data

def train_model(stock_data):
    td=stock_data.sort_values("date").dropna(subset=features+[target])
    if len(td)<20: raise ValueError("Not enough records")
    split=int(len(td)*0.8)
    model=RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=-1)
    model.fit(td[features].iloc[:split], td[target].iloc[:split])
    pred=model.predict(td[features].iloc[split:]); y=td[target].iloc[split:]
    return model, mean_absolute_error(y,pred), np.sqrt(mean_squared_error(y,pred)), r2_score(y,pred), pd.DataFrame({"Actual Price":y.values,"Predicted Price":pred})

def create_excel(data):
    out=BytesIO()
    with pd.ExcelWriter(out,engine="openpyxl") as w: data.to_excel(w,sheet_name="Stock Analysis",index=False)
    out.seek(0); return out

if run:
    try:
        stock_data=df[df["symbol"]==selected_symbol].copy().sort_values("date")
        with st.spinner("Fetching live data..."): live=get_live_data(ticker_input.strip().upper())
        live_price, prev = live["price"], live["previous_close"]
        change=live_price-prev; change_pct=(change/prev*100) if prev else 0
        c1,c2,c3,c4=st.columns(4)
        c1.metric("💰 Live Price",f"₹{live_price:.2f}",f"{change:.2f} ({change_pct:.2f}%)")
        c2.metric("🔺 Today's High",f"₹{live['high']:.2f}")
        c3.metric("🔻 Today's Low",f"₹{live['low']:.2f}")
        c4.metric("📦 Volume",f"{live['volume']:,}")
        st.caption(f"Last updated: {live['updated_time']}")
        st.success("🟢 UP TREND") if change_pct>0 else st.error("🔴 DOWN TREND") if change_pct<0 else st.info("⚪ SIDEWAYS")
        chart_data=get_chart_data(ticker_input.strip().upper())
        ind=calculate_indicators(chart_data); latest_ind=ind.dropna().iloc[-1]
        tab1,tab2,tab3=st.tabs(["📊 Technical Charts","🤖 Prediction","📋 Data & Report"])
        with tab1:
            c1,c2,c3=st.columns(3)
            c1.metric("RSI",f"{latest_ind['RSI']:.2f}"); c2.metric("MACD",f"{latest_ind['MACD']:.2f}"); c3.metric("MA 5",f"₹{latest_ind['MA_5']:.2f}")
            if latest_ind["RSI"]>70: st.warning("RSI: Overbought")
            elif latest_ind["RSI"]<30: st.info("RSI: Oversold")
            fig=go.Figure(data=[go.Candlestick(x=chart_data.index,open=chart_data["Open"],high=chart_data["High"],low=chart_data["Low"],close=chart_data["Close"])])
            fig.update_layout(title="Candlestick Chart",template="plotly_dark",xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
            ma=go.Figure(); ma.add_trace(go.Scatter(x=ind.index,y=ind["Close"],name="Close")); ma.add_trace(go.Scatter(x=ind.index,y=ind["MA_5"],name="MA 5")); ma.add_trace(go.Scatter(x=ind.index,y=ind["MA_10"],name="MA 10")); ma.update_layout(title="Moving Average",template="plotly_dark"); st.plotly_chart(ma,use_container_width=True)
            rsi=go.Figure(); rsi.add_trace(go.Scatter(x=ind.index,y=ind["RSI"],name="RSI")); rsi.add_hline(y=70,line_dash="dash"); rsi.add_hline(y=30,line_dash="dash"); rsi.update_layout(title="RSI Analysis",template="plotly_dark"); st.plotly_chart(rsi,use_container_width=True)
            macd=go.Figure(); macd.add_trace(go.Scatter(x=ind.index,y=ind["MACD"],name="MACD")); macd.add_trace(go.Scatter(x=ind.index,y=ind["Signal"],name="Signal")); macd.update_layout(title="MACD Analysis",template="plotly_dark"); st.plotly_chart(macd,use_container_width=True)
        with st.spinner("Training Random Forest..."): model,mae,rmse,r2,comparison=train_model(stock_data)
        latest=stock_data.dropna(subset=features).iloc[-1].copy()
        latest["open"],latest["high"],latest["low"],latest["close"],latest["volume"]=live["open"],live["high"],live["low"],live_price,live["volume"]
        latest["Price_Range"]=live["high"]-live["low"]; latest["Open_Close_Diff"]=live["open"]-live_price; latest["Daily_Return"]=change_pct
        closes=stock_data["close"].dropna().tolist()+[live_price]; latest["MA_5"]=np.mean(closes[-5:]); latest["MA_10"]=np.mean(closes[-10:]); latest["Previous_Close"]=prev
        predicted=float(model.predict(pd.DataFrame([[latest[c] for c in features]],columns=features))[0])
        pred_pct=((predicted-live_price)/live_price*100) if live_price else 0
        with tab2:
            c1,c2,c3=st.columns(3); c1.metric("Current",f"₹{live_price:.2f}"); c2.metric("Predicted Next Day",f"₹{predicted:.2f}"); c3.metric("Change",f"{pred_pct:.2f}%")
            st.success("Predicted: UP 🟢") if predicted>live_price else st.error("Predicted: DOWN 🔴")
            cf=go.Figure(); cf.add_trace(go.Scatter(y=comparison["Actual Price"],name="Actual")); cf.add_trace(go.Scatter(y=comparison["Predicted Price"],name="Predicted")); cf.update_layout(title="Actual vs Predicted",template="plotly_dark"); st.plotly_chart(cf,use_container_width=True)
            c1,c2,c3=st.columns(3); c1.metric("MAE",f"{mae:.2f}"); c2.metric("RMSE",f"{rmse:.2f}"); c3.metric("R2 Score",f"{r2:.4f}")
        with tab3:
            st.dataframe(stock_data[["date","open","high","low","close","volume"]].tail(10),use_container_width=True)
            report=stock_data[["date","open","high","low","close","volume"]].tail(100).copy(); report["Predicted_Next_Close"]=np.nan; report.loc[report.index[-1],"Predicted_Next_Close"]=predicted
            st.download_button("⬇️ Download Excel Report",create_excel(report),"Stock_Market_Analysis.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            if watchlist:
                rows=[]
                for s in watchlist:
                    try:
                        w=get_live_data(s+".NS"); ch=w["price"]-w["previous_close"]; rows.append({"Stock":s,"Live Price":w["price"],"Change %":round(ch/w["previous_close"]*100,2)})
                    except: rows.append({"Stock":s,"Live Price":"Unavailable","Change %":"-"})
                st.subheader("Watchlist"); st.dataframe(pd.DataFrame(rows),use_container_width=True)
    except Exception as e:
        st.error(f"Analysis Error: {e}")

st.caption("Educational purpose only, not trading advice.")
