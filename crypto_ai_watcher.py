"""
Crypto AI Vision Market Watcher（修正版）
- 抓 K 線 → 畫圖 → Gemini 兩關（看圖認型態 → 定多空、時機、點位）→ 程式再驗一次 → 推 Telegram
- 修正重點：多空方向一定要明確、AI 回傳亂值不會當掉、進場點不能離現價太遠、
  狀態檔可保存（冷卻 / 已掃描 K 棒 / Telegram offset）、排程延遲也不會漏掃、API key 不放網址
"""

import argparse
import base64
import html
import io
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import ccxt
import matplotlib

matplotlib.use("Agg")  # 沒有螢幕的伺服器 / GitHub Actions 也能畫圖
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
import requests


# ==================== 使用者設定區（都可用環境變數覆寫） ====================
EXCHANGE_ID = os.getenv("EXCHANGE_ID", "bingx")
FALLBACK_EXCHANGE_ID = os.getenv("FALLBACK_EXCHANGE_ID", "gate")
SYMBOLS = os.getenv("SYMBOLS", "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,SUI/USDT:USDT,ZEC/USDT:USDT").split(",")
TIMEFRAMES = os.getenv("TIMEFRAMES", "30m,1h,4h,1d").split(",")
CANDLE_LIMIT = 200
PLOT_BARS = 85
MIN_AI_CONFIDENCE = int(os.getenv("MIN_AI_CONFIDENCE", "7"))
AI_BT_WORKERS = int(os.getenv("AI_BT_WORKERS", "4"))  # AI 回測同時幾個請求
STRATEGY = os.getenv("STRATEGY", "fib")  # fib=斐波那契（預設）；pattern=舊版型態辨識
FIB_MIN_LEG_ATR = float(os.getenv("FIB_MIN_LEG_ATR", "9"))   # 波段至少要幾倍 ATR 才算數（回測：小於 9 倍的波段勝率與期望值都較差）
FIB_MAX_BARS_AFTER = int(os.getenv("FIB_MAX_BARS_AFTER", "40"))  # 波段高低點之後最多幾根 K 線內有效
FIB_PENDING_BARS = int(os.getenv("FIB_PENDING_BARS", "8"))    # 0.618 限價掛單有效幾根 K 線
FIB_AT_LEVEL_ATR = float(os.getenv("FIB_AT_LEVEL_ATR", "0.3"))  # 現價離 0.618/0.786 在幾倍 ATR 內＝「剛好在點位」，可現價進場
FIB_CONFIRM_MIN = int(os.getenv("FIB_CONFIRM_MIN", "1"))     # 到點位後至少要幾個反轉確認才叫你進場
FIB_SL_ATR = float(os.getenv("FIB_SL_ATR", "0.5"))           # 止損放在結構高/低點外側幾倍 ATR
FIB_INVALID_LEVEL = float(os.getenv("FIB_INVALID_LEVEL", "0.786"))  # 收盤超過（或剛好等於）這個回撤位＝構想失效
STRATEGY_VERSION = "fib-v15"  # 寫進訊號編號與事件紀錄；同一商品＋週期＋收盤時間＋版本只處理一次
def _parse_steps(txt: str) -> list[tuple[float, float]]:
    out = []
    for part in txt.replace(" ", "").split(","):
        if ":" in part:
            a, b = part.split(":", 1)
            try:
                out.append((float(a), float(b)))
            except ValueError:
                pass
    return sorted(out)


# 回吐保護：順勢走到 +觸發R 後，把止損移到「鎖定R」（0＝保本含手續費）；之後回到這個價就套保出場並通知
# 例："1:0,2:1"＝走到 +1R 移保本、走到 +2R 鎖 +1R；設成空字串＝關閉
PROTECT_STEPS = _parse_steps(os.getenv("PROTECT_STEPS", ""))  # 預設關閉：改用下面的 AI 持倉檢查
# 持倉檢查：成交後先順勢走到「下兩個斐波那契位」（沒有斐波那契就 +1R），之後回吐超過一半 → AI 判斷續抱／套保／出場
REVIEW_ON = os.getenv("REVIEW_ON", "1") != "0"
REVIEW_GIVEBACK = float(os.getenv("REVIEW_GIVEBACK", "0.5"))     # 回吐幾成才檢查
REVIEW_ALERT_RISK = int(os.getenv("REVIEW_ALERT_RISK", "6"))     # AI 反轉風險分數到幾分才通知
REVIEW_MAX = int(os.getenv("REVIEW_MAX", "3"))                   # 每筆最多檢查幾次
FIB_CONFIRM_MODE = os.getenv("FIB_CONFIRM_MODE", "next")  # next＝候選K＋下一根收盤確認（ZEC 報告）；same_bar＝舊版同根反轉確認
INVALID_EXIT = os.getenv("INVALID_EXIT", "1") != "0"  # 已成交後收盤越過失效價就先出場；0＝成交後只看硬止損
SHOW_FILLED_ZONES = os.getenv("SHOW_FILLED_ZONES", "0") == "1"  # 已回補的 OB/FVG 預設不畫
PIVOT_K = int(os.getenv("PIVOT_K", "2"))  # 轉折高低點：左右各幾根已收盤 K 棒都要嚴格低於/高於中間那根
# ---- 升級建議：風控 / 評分 / 出場 ----
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "0"))  # 帳戶資金（USDT），0＝不顯示倉位計算
RISK_PCT = float(os.getenv("RISK_PCT", "1"))               # 單筆最多虧帳戶幾 %
MMR = float(os.getenv("MMR", "0.005"))                      # 維持保證金率（估強平用）
FEE_PCT = float(os.getenv("FEE_PCT", "0.05"))               # 單邊手續費 %（成績與回測扣除）
TP1_CLOSE_PCT = float(os.getenv("TP1_CLOSE_PCT", "0.5"))    # 到 TP1 先平幾成，剩餘止損移到保本
MIN_RULE_SCORE = float(os.getenv("MIN_RULE_SCORE", "6"))    # 規則評分門檻（0–10）
SLIPPAGE_PCT = float(os.getenv("SLIPPAGE_PCT", "0.05"))     # 預估滑價 %（倉位與保本價計算用）
OOS_SPLIT = float(os.getenv("OOS_SPLIT", "0.7"))            # 回測：前 70% 樣本內、後 30% 樣本外
_MARKETS: dict[str, dict[str, Any]] = {}   # 交易所合約規格（數量精度、最小下單量、合約面額）
_FUNDING: dict[str, float] = {}            # 最新資金費率
_PRECISION_EX: Any = None
LTF_CONFIRM = os.getenv("LTF_CONFIRM", "1") != "0"          # 用小週期 CHoCH 當進場確認
LTF_MAP = {"15m": "5m", "30m": "5m", "1h": "15m", "2h": "15m", "4h": "1h", "1d": "4h"}
HTF2_MAP = {"15m": "4h", "30m": "1d", "1h": "1d", "2h": "1w", "4h": "1w"}  # 再大一級（日線方向）
_HTF2: dict[str, str] = {}  # 第一步算好的再大一級趨勢，分析時唯讀
FIB_USE_AI = os.getenv("FIB_USE_AI", "1") != "0"              # 斐波那契訊號再給 AI 看圖複審打分
FIB_LEVELS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
# ---- 提高勝率用的過濾（都可用環境變數調整或關閉） ----
HTF_FILTER = os.getenv("HTF_FILTER", "align")   # align=必須順大週期（回測較好，預設）；against=只排除逆勢；off=關閉
ENTRY_STYLE = os.getenv("ENTRY_STYLE", "limit")  # limit=在 0.618/0.786 直接掛限價（回測較好，預設）；confirm=舊版等反轉確認才進
ONE_AT_A_TIME = os.getenv("ONE_AT_A_TIME", "1") != "0"  # 同幣同週期一次只拿一筆：有部位時不推新單；一張成交就撤其他掛單
TP1_R = float(os.getenv("TP1_R", "0.5"))          # 限價模式：TP1 放在 +幾 R（到了平 TP1_CLOSE_PCT，剩餘保本、放到原本的前高/前低）
MIN_SL_ATR = float(os.getenv("MIN_SL_ATR", "0.8"))  # 止損至少要離入場幾倍 ATR，太窄容易被洗掉
RSI_CHASE = float(os.getenv("RSI_CHASE", "75"))     # 市價做多 RSI 高於此值（做空低於 100-此值）視為追高殺低
VOL_CONFIRM = float(os.getenv("VOL_CONFIRM", "1.2"))  # 突破型態市價進場，訊號 K 棒量要 ≥ 均量幾倍；0=關閉
HIGH_SCORE = int(os.getenv("HIGH_SCORE", "8"))                       # 達到幾分顯示「高分精選」
MAX_MARGIN_LOSS_PCT = float(os.getenv("MAX_MARGIN_LOSS_PCT", "0.15"))  # 打到止損約虧保證金比例
MAX_LEVERAGE = int(os.getenv("MAX_LEVERAGE", "20"))
MIN_RR = float(os.getenv("MIN_RR", "1.5"))                            # 最低風報比，低於就不推
MAX_ENTRY_ATR = float(os.getenv("MAX_ENTRY_ATR", "1.5"))              # 進場點離現價最多幾倍 ATR
HISTORY_FILE = Path(os.getenv("HISTORY_FILE", "state/sent_history.json"))
CHECK_MAX_AGE_MIN = int(os.getenv("CHECK_MAX_AGE_MIN", "120"))        # 太舊的 /check 指令不理
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
FETCH_WORKERS = int(os.getenv("FETCH_WORKERS", "6"))                  # 同時抓幾組 K 線（遇到 429 限流就調低）                      # 同時分析幾組；遇到 429 限流就調低
CHART_DPI_AI = int(os.getenv("CHART_DPI_AI", "90"))                   # 給 AI 看的圖解析度，越小越快

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")     # AI 思考深度 low/high，留空=模型預設
GEMINI_FALLBACK_MODELS = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-flash-latest").split(",")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
# ==========================================================================

TF_MINUTES_MAP = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "1d": 1440, "1w": 10080}
HTF_MAP = {"15m": "1h", "30m": "4h", "1h": "4h", "2h": "1d", "4h": "1d", "1d": "1w"}  # 每個週期參考的大週期
COOLDOWN_HOURS_MAP = {"15m": 2, "30m": 3, "1h": 6, "2h": 10, "4h": 16, "1d": 48}
TZ_TW = timezone(timedelta(hours=8))
CAPTION_LIMIT = 1000  # Telegram 圖片說明上限 1024 字，留點餘裕
_state_lock = threading.Lock()
_send_lock = threading.Lock()
_render_lock = threading.Lock()


# -------------------- 小工具：把 AI 回傳的亂值安全轉型 --------------------
def _to_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if np.isfinite(v) else None
    m = re.search(r"-?\d+(?:\.\d+)?", str(v).replace(",", ""))
    return float(m.group()) if m else None


def _to_int(v: Any, default: int = 0) -> int:
    f = _to_float(v)  # "7/10" → 7、"7.5" → 7
    return int(f) if f is not None else default


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "y", "是")


def _redact(text: str) -> str:
    """錯誤訊息裡如果夾帶金鑰就遮掉，避免被推到 Telegram"""
    for secret in (GEMINI_API_KEY, TELEGRAM_BOT_TOKEN):
        if secret:
            text = text.replace(secret, "***")
    return text


def _round_px(val: float) -> float:
    """點位取到和訊息顯示一樣的小數位：圖上寫 61.02，規則就用 61.02 判斷（邊界不會差一點點）"""
    a = abs(val)
    return round(val, 1 if a >= 1000 else 2 if a >= 10 else 3 if a >= 1 else 5)


def _fmt_price(val: float) -> str:
    if val >= 1000:
        return f"{val:,.1f}"
    if val >= 10:
        return f"{val:.2f}"
    if val >= 1:
        return f"{val:.3f}"
    return f"{val:.5f}"


# -------------------- 狀態檔（冷卻 / 已掃描 / Telegram offset） --------------------
def load_state() -> dict[str, Any]:
    state: dict[str, Any] = {"sent": {}, "scanned": {}, "active": {}, "tg_offset": 0}
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "sent" in data:
                    state.update(data)
                    state.setdefault("active", {})
                else:  # 舊版格式：整個檔案就是 sent
                    state["sent"] = data
        except Exception as exc:
            print(f"[狀態檔讀取失敗，重新開始] {exc}")
    return state


def save_state(state: dict[str, Any]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(HISTORY_FILE)


def is_in_cooldown_precheck(
    state: dict[str, Any], symbol: str, tf: str, current_price: float | None = None
) -> tuple[bool, str]:
    """呼叫 AI 前先檢查冷卻；價格離上次進場點 > 2% 則提早解除"""
    rec = state["sent"].get(f"{symbol}|{tf}")
    if not isinstance(rec, dict):
        return False, ""
    elapsed_hours = (time.time() - (_to_float(rec.get("ts")) or 0)) / 3600
    if elapsed_hours >= COOLDOWN_HOURS_MAP.get(tf, 3):
        return False, ""
    last_entry = _to_float(rec.get("entry")) or 0
    if current_price and last_entry > 0 and abs(current_price - last_entry) / last_entry > 0.02:
        return False, ""
    return True, str(rec.get("pattern") or "已推播結構")


# -------------------- 點位檢查與槓桿 --------------------
def _validate_trade_plan(
    direction: str, entry: float, stop_loss: float, take_profit: float, last_price: float, atr: float,
    max_entry_atr: float | None = None,
) -> tuple[bool, str]:
    """程式端再驗一次 AI 的點位：方向、止損距離、風報比、離現價距離"""
    if min(entry, stop_loss, take_profit) <= 0:
        return False, "點位數值異常 (<= 0)"
    sl_pct = abs(entry - stop_loss) / entry
    if sl_pct <= 0.001:
        return False, f"止損距離過窄 ({sl_pct * 100:.3f}%)"
    if direction == "long" and not (stop_loss < entry < take_profit):
        return False, "做多點位順序錯誤（應為 止損 < 入場 < 止盈）"
    if direction == "short" and not (take_profit < entry < stop_loss):
        return False, "做空點位順序錯誤（應為 止盈 < 入場 < 止損）"
    rr = abs(take_profit - entry) / abs(entry - stop_loss)
    if rr < MIN_RR:
        return False, f"風報比太低 (1:{rr:.2f} < 1:{MIN_RR})"
    if atr > 0 and abs(entry - stop_loss) < MIN_SL_ATR * atr:
        return False, f"止損太窄（只有 {abs(entry - stop_loss) / atr:.2f} 倍 ATR，容易被正常波動洗掉）"
    if max_entry_atr is None:
        max_entry_atr = MAX_ENTRY_ATR
    if atr > 0 and abs(entry - last_price) > max_entry_atr * atr:
        return False, f"入場點離現價太遠（{abs(entry - last_price) / atr:.1f} 倍 ATR）"
    return True, ""


def _suggest_leverage(entry: float, stop_loss: float) -> tuple[int, float, float]:
    """依止損距離算建議槓桿，讓打損約虧保證金 MAX_MARGIN_LOSS_PCT（1x ~ MAX_LEVERAGE）"""
    sl_pct = abs(entry - stop_loss) / entry
    lev = max(1, min(MAX_LEVERAGE, int(MAX_MARGIN_LOSS_PCT / sl_pct)))
    return lev, sl_pct * 100, sl_pct * lev * 100


# -------------------- 交易所資料 --------------------
def fetch_ticker_price(
    exchange: ccxt.Exchange, symbol: str, fallback_exchange: ccxt.Exchange | None = None
) -> float | None:
    for ex in (exchange, fallback_exchange):
        if ex is None:
            continue
        try:
            ticker = ex.fetch_ticker(symbol)
            price = ticker.get("last") or ticker.get("close")
            if price:
                return float(price)
        except Exception:
            continue
    return None


def _ohlcv_to_df(ohlcv: list, timeframe: str) -> pd.DataFrame:
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    # 只丟掉「還沒收盤」的最後一根（舊版不管有沒有收盤都丟）
    tf_min = TF_MINUTES_MAP.get(timeframe, 30)
    if len(df) > 2:
        last_close = df["dt"].iloc[-1] + pd.Timedelta(minutes=tf_min)
        if last_close > pd.Timestamp.now(tz="UTC"):
            nxt = float(df["open"].iloc[-1])
            df = df.iloc[:-1].reset_index(drop=True)
            df.attrs["next_open"] = nxt  # 下一根（尚未收盤）的開盤價＝確認後最早可成交的價格
            df.attrs["live"] = float(ohlcv[-1][4])  # 即時價（還沒收盤那根的最新價）
            return df
    return df.reset_index(drop=True)


def fetch_ohlcv(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    limit: int = 200,
    fallback_exchange: ccxt.Exchange | None = None,
) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, 3):
        try:
            d = _ohlcv_to_df(exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit), timeframe)
            d.attrs["source"] = exchange.id
            return d
        except Exception as exc:
            last_err = exc
            print(f"[重試 {attempt}/2] {exchange.id} 抓取 {symbol} {timeframe} 失敗: {exc}")
            time.sleep(1.5 * attempt)

    if fallback_exchange is not None:
        print(f"[切換備援] 改用 {fallback_exchange.id} 抓取 {symbol} {timeframe}")
        d = _ohlcv_to_df(fallback_exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit), timeframe)
        d.attrs["source"] = fallback_exchange.id
        return d

    raise RuntimeError(f"無法取得 {symbol} {timeframe} 資料: {last_err}")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """EMA20、EMA50、RSI(14)、ATR(14)（Wilder 平滑，對齊 TradingView）與 20 週期均量"""
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["vol_ma20"] = df["volume"].shift(1).rolling(20).mean()  # 前 20 根已收盤均量（不含本根）
    return df


def _extract_chart_pivots(plot_df: pd.DataFrame, window: int = 3) -> list[dict[str, Any]]:
    pivots: list[dict[str, Any]] = []
    for i in range(window, len(plot_df) - window):
        h_slice = plot_df["high"].iloc[i - window : i + window + 1]
        l_slice = plot_df["low"].iloc[i - window : i + window + 1]
        if plot_df["high"].iloc[i] == h_slice.max():
            pivots.append({"bar": int(i), "type": "high", "price": round(float(plot_df["high"].iloc[i]), 5)})
        if plot_df["low"].iloc[i] == l_slice.min():
            pivots.append({"bar": int(i), "type": "low", "price": round(float(plot_df["low"].iloc[i]), 5)})
    return pivots[-16:]


# -------------------- Gemini --------------------
def _extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group())
        raise


def _call_gemini(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """遇 429/5xx 退避重試；模型不存在(404)或不支援(400)就換下一個模型"""
    if not GEMINI_API_KEY:
        raise RuntimeError("請設定 GEMINI_API_KEY")

    models = [m.strip() for m in [GEMINI_MODEL, *GEMINI_FALLBACK_MODELS] if m.strip()]
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}  # key 放 header，不放網址
    gen_cfg: dict[str, Any] = {"responseMimeType": "application/json"}
    if GEMINI_THINKING_LEVEL:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": GEMINI_THINKING_LEVEL}  # 少想一點 = 快很多
    last_err = "Gemini API 呼叫失敗"
    for model_name in dict.fromkeys(models):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        cfg = dict(gen_cfg)
        for attempt in range(1, 4):
            payload = {"contents": [{"parts": parts}], "generationConfig": cfg}
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=(10, 90))
            except requests.exceptions.RequestException as exc:
                last_err = f"{model_name} 連線失敗: {type(exc).__name__}"
                time.sleep(3 * attempt)
                continue
            if resp.status_code == 400 and "thinkingConfig" in cfg:
                cfg.pop("thinkingConfig")  # 這個模型不支援思考深度設定，拿掉再試
                continue
            if resp.status_code in (400, 404):
                last_err = f"{model_name} 回 {resp.status_code}（模型名稱錯誤或不支援）"
                print(f"[Gemini] {last_err}，改用下一個模型")
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"{model_name} 回 {resp.status_code}"
                retry_s = _to_float(resp.headers.get("Retry-After")) or 5 * attempt
                print(f"[Gemini] {last_err}，等待 {retry_s:.0f}s")
                time.sleep(min(retry_s, 60))
                continue
            if resp.status_code != 200:
                last_err = f"{model_name} 回 {resp.status_code}"
                break
            try:
                cand = resp.json()["candidates"][0]
                text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
                parsed = _extract_json(text)
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                if isinstance(parsed, dict):
                    return parsed
                last_err = f"{model_name} 回傳非預期 JSON"
            except (KeyError, IndexError, ValueError) as exc:
                last_err = f"{model_name} 回傳解析失敗: {type(exc).__name__}"
    raise RuntimeError(last_err)


# -------------------- 畫圖 --------------------
def render_chart_png(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    entry: float | None = None,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    trend_lines: list | None = None,
    high_score: int | None = None,
    dpi: int = 180,
    fib: dict[str, Any] | None = None,
    take_profit2: float | None = None,
    projection: list[tuple[float, float, str]] | None = None,
    marks: dict[str, Any] | None = None,
) -> bytes:
    if "ema20" not in df.columns:
        df = add_indicators(df.copy())

    plot_df = df.tail(PLOT_BARS).copy().reset_index(drop=True)
    plot_df["dt_tw"] = plot_df["dt"].dt.tz_convert(TZ_TW).dt.tz_localize(None)
    plot_df_idx = plot_df.set_index("dt_tw")

    ohlcv_df = plot_df_idx[["open", "high", "low", "close", "volume"]].copy()
    ohlcv_df.columns = ["Open", "High", "Low", "Close", "Volume"]

    mc = mpf.make_marketcolors(
        up="#0ecb81", down="#f6465d", edge="inherit", wick="inherit",
        volume={"up": "#0ecb81", "down": "#f6465d"},
    )
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds", marketcolors=mc, facecolor="#0b0e11", figcolor="#0b0e11",
        gridcolor="#1a1e26", gridstyle="-", y_on_right=True,
        rc={
            "axes.edgecolor": "#262b36", "xtick.color": "#848e9c", "ytick.color": "#848e9c",
            "axes.labelcolor": "#848e9c", "text.color": "#eaecef",
        },
    )
    addplots = [
        mpf.make_addplot(plot_df_idx["ema20"], color="#29b6f6", width=0.9, panel=0),
        mpf.make_addplot(plot_df_idx["ema50"], color="#ffa726", width=0.9, panel=0),
    ]

    chart_min = float(plot_df["low"].min())
    chart_max = float(plot_df["high"].max())
    last_price = float(ohlcv_df["Close"].iloc[-1])

    def _valid_price(v: float | None) -> float | None:
        if v is None or v <= 0:
            return None
        return float(v) if chart_min * 0.8 <= float(v) <= chart_max * 1.2 else None

    entry_v, sl_v, tp_v = _valid_price(entry), _valid_price(stop_loss), _valid_price(take_profit)
    tp2_v = _valid_price(take_profit2)
    proj_ext = max((p[0] for p in projection), default=0) if projection else 0

    all_y = [chart_min, chart_max] + [v for v in (entry_v, sl_v, tp_v, tp2_v) if v is not None]
    y_min, y_max = min(all_y), max(all_y)
    y_pad = (y_max - y_min) * 0.09 if y_max > y_min else y_max * 0.02
    y_lo, y_hi = y_min - y_pad, y_max + y_pad

    is_high = high_score is not None and high_score >= HIGH_SCORE
    title_str = f"{symbol}  ·  {timeframe}  (UTC+8)"

    buf = io.BytesIO()
    fig, axes = mpf.plot(
        ohlcv_df, type="candle", volume=True, panel_ratios=(5, 1.2), addplot=addplots, style=style,
        figsize=(12.5, 7.3), xlim=(-1, len(ohlcv_df) + max(18, proj_ext + 16)), ylim=(y_lo, y_hi),
        returnfig=True, tight_layout=True,
    )

    try:
        ax_main = axes[0]
        n = len(ohlcv_df)
        # 標題移出價格區：左邊商品週期，右邊觀察價／取消條件／止損
        if marks and marks.get("bar_info"):
            ax_main.text(0, 1.006, marks["bar_info"], transform=ax_main.transAxes, fontsize=7.5, color="#848e9c",
                         va="bottom", ha="left")
        ax_main.set_title(title_str, loc="left", fontsize=11, color="#eaecef", fontweight="bold",
                          pad=20 if marks and marks.get("bar_info") else 8)
        if marks and marks.get("info"):
            ax_main.set_title(marks["info"], loc="right", fontsize=8, color="#f0b90b",
                              pad=20 if marks.get("bar_info") else 8)
        if len(axes) > 2:  # 均線與量能說明放在成交量區
            ax_v = axes[2]
            ax_v.text(0.005, 0.95, "EMA20", color="#29b6f6", fontsize=7.5, transform=ax_v.transAxes, va="top", ha="left")
            ax_v.text(0.045, 0.95, "EMA50", color="#ffa726", fontsize=7.5, transform=ax_v.transAxes, va="top", ha="left")
            vr = (marks or {}).get("vol_ratio")
            if vr:
                ax_v.text(0.09, 0.95, f"Vol / prev-20 avg = {vr:.2f}", color="#b2b5be", fontsize=7.5,
                          transform=ax_v.transAxes, va="top", ha="left")

        if is_high:
            ax_main.text(
                0.015, 0.03, f" ★ AI SCORE {high_score}/10 ★ ", transform=ax_main.transAxes,
                color="#0b0e11", fontsize=10.5, fontweight="bold", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0b90b", edgecolor="#fff3cd", linewidth=1.5),
                zorder=10,
            )

        if isinstance(trend_lines, list):
            for line in trend_lines:
                if not isinstance(line, list) or len(line) < 2:
                    continue
                xs, ys = [], []
                for pt in line:
                    if isinstance(pt, (list, tuple)) and len(pt) == 2:
                        bx, py = _to_float(pt[0]), _to_float(pt[1])
                        if bx is None or py is None:
                            continue
                        if chart_min * 0.85 <= py <= chart_max * 1.15:
                            xs.append(max(0.0, min(float(n - 1), bx)))
                            ys.append(py)
                if len(xs) >= 2:
                    ax_main.plot(xs, ys, color="#b2b5be", linewidth=2.0, alpha=0.9, zorder=5)

        if fib:  # 斐波那契回撤線：從波段起點畫到右側，0.5–0.618 黃金區上色
            a_bar = int(fib["a_bar"])
            lv = fib["levels"]
            if 0.5 in lv and 0.618 in lv:
                ax_main.fill_between([a_bar, n + 0.5], lv[0.5], lv[0.618], color="#f0b90b", alpha=0.10, zorder=1)
            x_end = n + max(18, proj_ext + 16)
            for r, price in sorted(lv.items()):
                col = "#f0b90b" if r in (0.5, 0.618) else "#7e57c2" if r in (0.0, 1.0) else "#9598a1"
                ax_main.plot([a_bar, n + 0.5], [price, price], color=col, linewidth=0.8, alpha=0.85, zorder=2)
                ax_main.plot([n + 0.5, x_end], [price, price], color=col, linewidth=0.6, alpha=0.4, zorder=2)  # 延伸到右側
                if entry_v is not None and 0 < r < 1 and min(last_price, entry_v) < price < max(last_price, entry_v):
                    ax_main.text(n + 0.6, price, f"{r:g} {_fmt_price(price)} ", color=col, fontsize=7.5, va="bottom",
                                 ha="left", zorder=7)  # 現價到觀察價之間沿途的壓力/支撐
                ax_main.text(
                    a_bar - 0.5, price, f"{r:g} ({_fmt_price(price)})", color=col, fontsize=7.5,
                    va="center", ha="right", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#0b0e11", edgecolor="none", alpha=0.75),
                )
            ax_main.plot(
                [a_bar, int(fib["b_bar"])], [lv[1.0], lv[0.0]], color="#7e57c2", linewidth=1.2,
                linestyle=":", alpha=0.45, zorder=3,
            )

        if marks:  # OB / FVG 區域、BOS、CHoCH、確認 K 棒、失效價
            for z in marks.get("zones", []):
                if z["filled"] and not SHOW_FILLED_ZONES:
                    continue  # 已回補（FVG 被完全回補／OB 被收盤穿越）預設不畫，避免蓋住 K 棒
                col = "#42a5f5" if z["kind"] == "FVG" else "#ab47bc"
                x0 = max(0, int(z["bar"]))  # 和圖上同一段 K 線的索引
                ax_main.fill_between([x0, n + 0.5], z["lo"], z["hi"], color=col, alpha=0.06 if z["filled"] else 0.14, zorder=1)
                ax_main.text(n + 0.6, (z["lo"] + z["hi"]) / 2,
                             f"{z['kind']} {_fmt_price(z['lo'])}-{_fmt_price(z['hi'])}{' (filled)' if z['filled'] else ''}", color=col,
                             fontsize=7, va="center", ha="left", zorder=7)
            bos = marks.get("bos")
            if bos:
                ax_main.plot([bos[0], bos[1]], [bos[2], bos[2]], color="#eaecef", linewidth=1, linestyle="--", zorder=4)
                ax_main.text(bos[1], bos[2], " BOS (close)", color="#eaecef", fontsize=7.5, va="center", ha="left", zorder=7)
            stx = marks.get("structure") or {}
            if stx.get("sweep"):
                s0, s1, sp = stx["sweep"]
                ax_main.plot([s0, s1], [sp, sp], color="#9598a1", linewidth=1, linestyle=":", zorder=4)
                ax_main.text((s0 + s1) / 2, sp, "Sweep (wick only, closed back)", color="#9598a1", fontsize=7.5, va="top",
                             ha="center", zorder=7)
            if stx.get("local"):
                l0, l1, lp = stx["local"]
                long_m = marks.get("long", True)
                ax_main.plot([l0, l1], [lp, lp], color="#26a69a" if not long_m else "#ef5350", linewidth=1.1,
                             linestyle="--", zorder=4)
                ax_main.text(l1, lp, f" local BOS {'up' if not long_m else 'down'}", color="#26a69a" if not long_m else "#ef5350",
                             fontsize=7.5, va="bottom", ha="left", zorder=7)
            if stx.get("hl"):
                hj, hp = stx["hl"]
                short_m = not marks.get("long", True)
                bj = marks.get("b_bar")
                if bj is not None:  # 用兩個低（高）點說明：L → HL（做多時 H → LH）
                    bp = float(plot_df["low"].iloc[bj] if short_m else plot_df["high"].iloc[bj])
                    ax_main.plot([bj, hj], [bp, hp], color="#b2b5be", linewidth=0.9, linestyle=":", zorder=4)
                    ax_main.text(bj, bp, "L" if short_m else "H", color="#b2b5be", fontsize=7.5,
                                 va="top" if short_m else "bottom", ha="center", zorder=7)
                ax_main.text(hj, hp, "HL" if short_m else "LH", color="#b2b5be", fontsize=7.5,
                             va="top" if short_m else "bottom", ha="center", zorder=7)
            if marks.get("choch") is not None:
                ax_main.axhline(marks["choch"], xmin=0.8, color="#26c6da", linewidth=1, linestyle=":", zorder=4)
                ax_main.text(n - 1, marks["choch"], "CHoCH ", color="#26c6da", fontsize=7.5, va="bottom", ha="right", zorder=7)
            if marks.get("confirm_bar"):
                long_m = marks.get("long", True)
                yy = float(plot_df["low"].iloc[-1]) if long_m else float(plot_df["high"].iloc[-1])
                ax_main.scatter([n - 1], [yy], marker="^" if long_m else "v", color="#f0b90b", s=70, zorder=9)
                ax_main.text(n - 1, yy, "Confirm" if long_m else "Confirm", color="#f0b90b", fontsize=7.5,
                             va="top" if long_m else "bottom", ha="center", zorder=9)
            same_px = entry_v is not None and marks.get("invalid") is not None and abs(marks["invalid"] - entry_v) < 1e-9
            if marks.get("invalid") is not None and not same_px:  # 和觀察價同價時只畫一條（規則寫在標題列）
                ax_main.axhline(marks["invalid"], color="#ff9800", linestyle=(0, (4, 3)), linewidth=1, alpha=0.9)
                inv_lab = ("Filled: exit on close " if marks.get("limit")
                           else "Cancel if unfilled (close) " if marks.get("cancel_px") is not None else "Exit on close ")
                ax_main.text(n + 0.5, marks["invalid"], f"{inv_lab}{_fmt_price(marks['invalid'])} ", color="#ff9800",
                             fontsize=7.5, va="bottom", ha="right", zorder=7)

        if projection:  # 預測走勢：現價 → 回撤到入場 → 止盈 1 → 止盈 2
            xs = [n - 1] + [n - 1 + p[0] for p in projection]
            ys = [last_price] + [p[1] for p in projection]
            watch_only = (marks or {}).get("cancel_px") is not None  # 觀察階段：只強調到下一個觀察位，遠端目標淡化
            if watch_only and len(xs) > 2:
                ax_main.plot(xs[:2], ys[:2], color="#f0b90b", linewidth=1.6, linestyle="--", alpha=0.9, zorder=6)
                ax_main.plot(xs[1:], ys[1:], color="#f0b90b", linewidth=1.0, linestyle=":", alpha=0.3, zorder=6)
                ax_main.text(xs[2], ys[2], ("if filled\n" if (marks or {}).get("limit") else "if confirmed\n"), color="#f0b90b",
                             fontsize=7, va="bottom", ha="right",
                             alpha=0.5, zorder=8)
            else:
                ax_main.plot(xs, ys, color="#f0b90b", linewidth=1.8, linestyle="--", alpha=0.95, zorder=6)
                ax_main.text(xs[-1], ys[-1], "Scenario (hypothetical)\n", color="#f0b90b", fontsize=7, va="bottom",
                             ha="right", alpha=0.8, zorder=8)
            ax_main.scatter(xs[1:], ys[1:], color="#f0b90b", s=22, zorder=7, alpha=0.5 if watch_only else 1)
            cpx = (marks or {}).get("cancel_px")
            if cpx is not None and len(xs) > 1 and (marks or {}).get("limit"):  # 限價：沒回到限價就先到 TP2 → 撤單（不穿過進場價）
                ax_main.plot([xs[0], xs[0] + 4], [ys[0], cpx], color="#ff9800", linewidth=1.3, linestyle="--", alpha=0.8, zorder=6)
                ax_main.text(xs[0] + 4, cpx, " Unfilled: cancel if TP2 first", color="#ff9800", fontsize=7.5, va="bottom",
                             ha="left", zorder=8)
            elif cpx is not None and len(xs) > 1:  # 取消情境：越過觀察價/失效價收盤 → 原路徑作廢
                ax_main.plot([xs[1], xs[1] + 4], [ys[1], cpx], color="#ff9800", linewidth=1.3, linestyle="--", alpha=0.8, zorder=6)
                ax_main.text(xs[1] + 4, cpx, " Cancel (unfilled, close)", color="#ff9800", fontsize=7.5, va="bottom",
                             ha="left", zorder=8)
            for (x_, y_), (_, _, lab) in zip(zip(xs[1:], ys[1:]), projection):
                ax_main.text(
                    x_, y_, f" {lab}", color="#f0b90b", fontsize=8, va="bottom", ha="center", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#0b0e11", edgecolor="none", alpha=0.7),
                )
        elif tp_v is not None:
            start_y = entry_v if entry_v is not None else last_price
            arrow_color = "#0ecb81" if tp_v >= start_y else "#f6465d"
            ax_main.annotate(
                "", xy=(n + 7, tp_v), xytext=(n - 1, start_y),
                arrowprops=dict(arrowstyle="->,head_width=0.45,head_length=0.6", color=arrow_color, lw=2.0, alpha=0.95),
                zorder=6,
            )

        for idx, val in (
            (int(plot_df["high"].idxmax()), float(plot_df["high"].max())),
            (int(plot_df["low"].idxmin()), float(plot_df["low"].min())),
        ):
            off = 6 if idx < n - 12 else -14
            ax_main.plot([idx, idx + off], [val, val], color="#eaecef", linewidth=0.9)
            ax_main.text(
                idx + off + (0.6 if off > 0 else -0.6), val, _fmt_price(val), color="#eaecef", fontsize=9,
                va="center", ha="left" if off > 0 else "right", fontweight="bold",
            )

        right_x = n + 1.5 + proj_ext
        if (marks or {}).get("limit") and entry_v is not None and sl_v is not None and tp_v is not None:
            ax_main.fill_between([n - 0.5, right_x], min(entry_v, sl_v), max(entry_v, sl_v), color="#f6465d", alpha=0.07, zorder=1)
            ax_main.fill_between([n - 0.5, right_x], min(entry_v, tp_v), max(entry_v, tp_v), color="#0ecb81", alpha=0.07, zorder=1)
        lines_to_draw: list[tuple[str, float, str, str, str]] = []
        if (marks or {}).get("limit"):
            lines_to_draw.append(("Close", last_price, "#b2b5be", "#1e2329", ":"))
        if tp2_v is not None:
            lines_to_draw.append(("TP2", tp2_v, "#0ecb81", "#0c261d", ":"))
        if tp_v is not None:
            lines_to_draw.append(("TP1" if tp2_v is not None else "TP", tp_v, "#0ecb81", "#0c261d", "--"))
        if entry_v is not None:
            lines_to_draw.append(((marks or {}).get("entry_label", "Entry"), entry_v, "#eaecef", "#1e2329", "-."))
        if sl_v is not None:
            lines_to_draw.append(("SL" if (marks or {}).get("cancel_px") is None else "SL (after fill)", sl_v, "#f6465d", "#2c1117", "--"))

        if lines_to_draw:
            lines_to_draw.sort(key=lambda item: item[1])
            min_gap = (y_hi - y_lo) * 0.06
            placed_ys: list[float] = []
            for label, price_val, edge_col, bg_col, ls in lines_to_draw:
                ax_main.axhline(price_val, color=edge_col, linestyle=ls, linewidth=1.2, alpha=0.95)
                label_y = price_val
                if placed_ys and (label_y - placed_ys[-1]) < min_gap:
                    label_y = placed_ys[-1] + min_gap
                placed_ys.append(label_y)
                ax_main.text(
                    right_x, label_y, f" {label} {_fmt_price(price_val)} ", color=edge_col, fontsize=9,
                    va="center", ha="left", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=bg_col, edgecolor=edge_col, linewidth=1),
                )
        else:
            ax_main.plot([n - 1, n + 1.2], [last_price, last_price], color="#eaecef", linestyle=":", linewidth=1.0)
            ax_main.text(
                right_x, last_price, f" {_fmt_price(last_price)} ", color="#eaecef", fontsize=9,
                va="center", ha="left", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#1e2329", edgecolor="#eaecef", linewidth=1),
            )

        fig.savefig(buf, dpi=dpi, bbox_inches="tight", facecolor="#0b0e11")
    finally:
        plt.close(fig)

    buf.seek(0)
    return buf.read()


# -------------------- AI 第一關：看圖認型態 --------------------
def stage1_detect_pattern_from_chart(
    symbol: str, timeframe: str, df: pd.DataFrame, raw_chart_bytes: bytes
) -> dict[str, Any]:
    plot_df = df.tail(PLOT_BARS).copy().reset_index(drop=True)
    n = len(plot_df)
    pivots = _extract_chart_pivots(plot_df, window=3)
    last_price = float(plot_df["close"].iloc[-1])
    img_b64 = base64.b64encode(raw_chart_bytes).decode("utf-8")

    prompt = f"""你是極度挑剔的實戰派技術分析師。請觀察這張 {symbol} ({timeframe} 週期、共 {n} 根 K 線，最左 bar 0、最右最新收盤 bar {n - 1}) 的 K 線圖。
目前收盤價 {_fmt_price(last_price)}，轉折點座標參考：
{json.dumps(pivots, ensure_ascii=False)}

【最高優先級淘汰條款 — 違反任一條就必須回傳 has_pattern = false】：
1. **嚴禁馬後炮（時效性）**：型態必須處於「剛成形接近頸線/邊線」或「剛突破/跌破後的 1～3 根 K 線內」。如果價格早就突破/跌破頸線並走完主要漲跌幅，**一律回傳 false**！
2. **嚴禁微型假型態（規模）**：M 頭 / W 底的兩個頂部或底部之間，**至少間隔 6 根以上 K 線**，且中間頸線回調幅度必須肉眼清晰可見。
3. **趨勢位置必須合理**：M 頭 / 頭肩頂必須出現在一段上漲後的高位；W 底 / 頭肩底必須出現在一段下跌後的低位。

通過淘汰條款後，再檢查最右側（最新走勢）是否**真正符合**以下任一定義（寧缺勿濫）：
1. 頭肩頂：3 個清楚獨立波峰（頭部明顯最高）與頸線。
2. 頭肩底：3 個清楚獨立波谷（頭部明顯最低）與頸線；單純 V 型反轉不算。
3. M 頭：2 個高度相近（誤差約 1.5% 內、間隔 ≥ 6 根）的高點與清楚頸線。
4. W 底：2 個深度相近（誤差約 1.5% 內、間隔 ≥ 6 根）的低點與清楚頸線。
5. 三角收斂 / 楔形：上緣 ≥ 2 高點、下緣 ≥ 2 低點，邊線向右收攏，價格在末端即將突破或剛突破。
6. 上升 / 下降通道或旗形：上下緣各 ≥ 2 個觸及點且大致平行，價格在通道邊緣或剛突破。
7. 關鍵支撐壓力突破 / 假突破獵取 (Liquidity Sweep)：最近 1～3 根 K 線明確放量突破，或長影線刺破前高前低後收回。

若沒有明確符合，請設 has_pattern = false。
若符合，先在 pattern_note 寫出各轉折點 bar 位置與間隔 K 線數，再回傳 trend_lines：
- 三角 / 楔形 / 通道：2 條獨立直線（上緣、下緣）。
- M 頭 / W 底 / 頭肩：1 條嚴格交替轉折的折線。
bias 規則：已確認方向填「偏多」或「偏空」；還在等突破填「待突破確認」，並在 key_level 填要突破/跌破的那條頸線或邊線價格。

只回傳純 JSON：
{{
  "has_pattern": true 或 false,
  "pattern_name": "型態名稱",
  "bias": "偏多" 或 "偏空" 或 "待突破確認",
  "key_level": 數字（頸線/邊線價格，沒有就填 null）,
  "trend_lines": [[[bar, price], [bar, price], ...]],
  "pattern_note": "轉折點 bar 位置、間隔 K 線數與結構說明"
}}"""

    return _call_gemini([
        {"text": prompt},
        {"inlineData": {"mimeType": "image/png", "data": img_b64}},
    ])


# -------------------- AI 第二關：定方向、時機、點位、評分 --------------------
def get_htf_trend(
    exchange: ccxt.Exchange, fallback_exchange: ccxt.Exchange | None, symbol: str, tf: str, cache: dict[str, str],
    htf: str | None = None,
) -> str:
    """大週期趨勢：up / down / range（收盤與 EMA20 都在 EMA50 上方=up，都在下方=down，其餘=range）"""
    htf = htf or HTF_MAP.get(tf)
    if not htf:
        return "range"
    ck = f"{symbol}|{htf}"
    if ck in cache:
        return cache[ck]
    try:
        hdf = add_indicators(fetch_ohlcv(exchange, symbol, htf, limit=120, fallback_exchange=fallback_exchange))
        c, e20, e50 = (float(hdf[x].iloc[-1]) for x in ("close", "ema20", "ema50"))
        trend = "up" if c > e50 and e20 > e50 else "down" if c < e50 and e20 < e50 else "range"
    except Exception as exc:
        print(f"[大週期] {symbol} {htf} 取得失敗，視為盤整: {_redact(str(exc))[:80]}")
        trend = "range"
    cache[ck] = trend
    return trend


HTF_TEXT = {"up": "上升趨勢", "down": "下降趨勢", "range": "盤整 / 不明確"}


def stage2_score_risk_and_plan(
    symbol: str, timeframe: str, df: pd.DataFrame, raw_chart_bytes: bytes, stage1_result: dict[str, Any],
    htf_trend: str = "range",
) -> dict[str, Any]:
    recent = df.tail(25)[["dt", "open", "high", "low", "close", "volume", "ema20", "ema50", "rsi", "atr"]].copy()
    recent["dt"] = recent["dt"].dt.tz_convert(TZ_TW).dt.strftime("%m-%d %H:%M")
    candles_text = recent.round(5).to_string(index=False)
    img_b64 = base64.b64encode(raw_chart_bytes).decode("utf-8")
    last_price = float(df["close"].iloc[-1])
    atr = float(df["atr"].iloc[-1])
    s1_short = {k: stage1_result.get(k) for k in ("pattern_name", "bias", "key_level", "pattern_note")}

    prompt = f"""你是極度嚴格的加密貨幣交易風控官。第一關在 {symbol} ({timeframe}) 發現了型態：
{json.dumps(s1_short, ensure_ascii=False)}

大週期（{HTF_MAP.get(timeframe, timeframe)}）趨勢：{HTF_TEXT.get(htf_trend, "不明確")}。逆大週期趨勢的計畫勝率較低，除非是非常明確的反轉型態，否則 risk_score 請給 5 以下。
最新收盤價 {_fmt_price(last_price)}，ATR(14) = {_fmt_price(atr)}。最近 25 根 K 線（時間為 UTC+8）：
{candles_text}

請對照 K 線圖與數據做複審並給出可執行的計畫：
1. 否決權：型態牽強、結構太小，或行情已走完一大段（追高殺低 / 馬後炮），risk_score 壓到 4 以下。
2. direction 必須二選一：「做多」或「做空」。若第一關是「待突破確認」，選你認為機率較高的突破方向，並用 entry_type「突破掛單」把入場設在 key_level 外側。
3. entry_type 三選一：
   - 「市價進場」：現在就可進場（入場價視為現價 {_fmt_price(last_price)}）
   - 「突破掛單」：等價格突破/跌破某價位才進
   - 「回踩限價」：等價格回踩到某價位才進
   入場點與現價距離不可超過 {MAX_ENTRY_ATR} 倍 ATR（約 {_fmt_price(MAX_ENTRY_ATR * atr)}）。
4. 止損放在型態失效的位置（不要只是固定百分比），且距離入場至少 {MIN_SL_ATR} 倍 ATR，避免被正常波動洗掉；止盈依型態量幅目標，風報比至少 1:{max(MIN_RR, 1.8)}。
5. valid_bars：這個計畫在幾根 {timeframe} K 線內有效（1～6 的整數），超過就作廢。
6. risk_score 1～10 整數，代表你對這筆計畫的信心（不是真實勝率）。

只回傳純 JSON（數字欄位只放數字，不要加單位或文字）：
{{
  "direction": "做多" 或 "做空",
  "entry_type": "市價進場" 或 "突破掛單" 或 "回踩限價",
  "entry": 數字,
  "stop_loss": 數字,
  "take_profit": 數字,
  "valid_bars": 整數,
  "entry_condition": "一句話寫出進場條件，例如：4H 收盤站上 98,500 後掛單",
  "risk_score": 整數,
  "risk_level": "低風險" 或 "中風險" 或 "高風險",
  "summary": "用 2 句繁體中文說明型態重點、風險理由與操作建議"
}}"""

    return _call_gemini([
        {"text": prompt},
        {"inlineData": {"mimeType": "image/png", "data": img_b64}},
    ])


# -------------------- Telegram --------------------
# ==================== 手動交易紀錄（只記帳，不會向交易所下單） ====================
TRADE_CMDS = ("/fill", "/fix", "/add", "/partial", "/close", "/cancel", "/status", "/history")
TRADE_CMD_MAX_AGE_H = 24  # 交易回報指令最多處理多久以前的訊息（排程延遲也不會漏記）


def _num(x: str) -> float | None:
    v = _to_float(str(x).replace(",", ""))
    return v if v is not None and np.isfinite(v) else None


def journal_replay(sig: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, Any]:
    """
    從逐筆操作重算整筆紀錄（同一份操作永遠算出同一個結果 → 重啟、更正都不會算錯）
    R 的分母＝回報均價到原止損的距離（移動止損也不改）；毛損益不含手續費與資金費。
    """
    sign = 1 if sig["direction"] == "long" else -1
    j: dict[str, Any] = {"avg": None, "qty": None, "rem_frac": 1.0, "rem_qty": None, "usdt": 0.0, "r": 0.0,
                         "status": "WATCH", "exits": []}
    for op in ops:
        kind = op["op"]
        if kind in ("fill", "fix"):
            j["avg"] = op["price"]
            if kind == "fill" or op.get("qty") is not None:
                j["qty"] = op.get("qty")
            j["rem_qty"] = j["qty"] * j["rem_frac"] if j["qty"] is not None else None
            j["status"] = "OPEN" if j["rem_frac"] > 1e-9 else "CLOSED"
            # 更正均價後，之前的出場重新計算
            j["usdt"], j["r"] = 0.0, 0.0
            for ex in j["exits"]:
                unit = abs(j["avg"] - sig["sl"]) or 1e-12
                j["r"] += ex["frac"] * (ex["price"] - j["avg"]) * sign / unit
                if j["qty"] is not None:
                    j["usdt"] += ex["frac"] * j["qty"] * (ex["price"] - j["avg"]) * sign
        elif kind == "add":  # 部分成交後又成交一部分：加權平均、數量相加（只在還沒分批出場前）
            q0 = j["qty"] or 0.0
            j["avg"] = (j["avg"] * q0 + op["price"] * op["qty"]) / (q0 + op["qty"])
            j["qty"] = q0 + op["qty"]
            j["rem_qty"] = j["qty"] * j["rem_frac"]
        elif kind in ("partial", "close"):
            frac = j["rem_frac"] * (op["pct"] / 100 if kind == "partial" else 1.0)
            unit = abs(j["avg"] - sig["sl"]) or 1e-12
            j["r"] += frac * (op["price"] - j["avg"]) * sign / unit
            if j["qty"] is not None:
                j["usdt"] += frac * j["qty"] * (op["price"] - j["avg"]) * sign
            j["exits"].append({"price": op["price"], "frac": frac, "ts": op["ts"]})
            j["rem_frac"] -= frac
            j["rem_qty"] = j["qty"] * j["rem_frac"] if j["qty"] is not None else None
            if kind == "close" or j["rem_frac"] <= 1e-9:
                j["rem_frac"], j["status"] = 0.0, "CLOSED"
                j["rem_qty"] = 0.0 if j["qty"] is not None else None
        elif kind == "cancel":
            j["status"] = "CANCELLED"
    return j


def _sig_line(sig: dict[str, Any]) -> str:
    when = datetime.fromtimestamp(sig["created"], TZ_TW).strftime("%m-%d %H:%M")
    return (f"<b>{sig['code']}</b> · {html.escape(sig['symbol'].split(':')[0])} · {sig['tf']} "
            f"{'多單' if sig['direction'] == 'long' else '空單'}（{when}）")


def _qty_txt(q: float | None, coin: str) -> str:
    return f"{q:g} {coin}" if q is not None else "未填數量"


def _find_signal(state: dict[str, Any], msg: dict[str, Any], args: list[str]) -> tuple[str | None, list[str], str]:
    """找出這次回報對應的「唯一一筆」訊號：回覆原訊息 > 訊號編號 > 幣名（同幣種多筆就請你選）"""
    sigs = state.get("signals", {})
    rep = (msg.get("reply_to_message") or {}).get("message_id")
    if rep:
        for code, s in sigs.items():
            if rep in s.get("msg_ids", []):
                return code, args, ""
    if args and args[0].upper() in sigs:
        return args[0].upper(), args[1:], ""
    if args and _num(args[0]) is None:
        coin = args[0].upper()
        live = [c for c, s in sigs.items() if s["symbol"].split("/")[0].upper() == coin
                and state.get("journal", {}).get(c, {}).get("status") not in ("CLOSED", "CANCELLED")
                and time.time() - s["created"] < 7 * 86400]
        if len(live) == 1:
            return live[0], args[1:], ""
        if not live:
            return None, args, f"找不到 7 天內可回報的 {html.escape(coin)} 訊號，沒有記錄。可用 /status 查看。"
        lst = "\n".join("• " + _sig_line(sigs[c]) for c in sorted(live))
        return None, args, (f"{html.escape(coin)} 有 {len(live)} 筆訊號，<b>這次沒有記帳</b>。請直接回覆那則訊號，"
                            f"或在指令裡寫編號，例如 <code>/fill {sorted(live)[0]} 645 2</code>：\n{lst}")
    return None, args, "請直接回覆那則訊號訊息再輸入指令（或寫訊號編號）。"


def _sync_tracking(state: dict[str, Any], sig: dict[str, Any], j: dict[str, Any]) -> None:
    """手動紀錄同步到程式的追蹤：有成交價就用成交價；你平倉或取消後就停止提醒"""
    for t in state.get("active", {}).values():
        if t.get("code") != sig["code"] or t.get("done"):
            continue
        if j["avg"] is not None and j["status"] == "OPEN":
            long_ = t["direction"] == "long"
            t.setdefault("entry_estimate", t["entry"])  # 程式的模擬成交價（觸價）留著，不被人工回報蓋掉
            t.setdefault("sim_triggered_ms", t.get("triggered_ms"))
            t.update(avg_fill_price=j["avg"], fill_qty=j["qty"], fill_source="manual", entry=j["avg"], be_px=be_price(j["avg"], long_), triggered=True,
                     status="ACTIVE", conditional=False)
            t.setdefault("triggered_ms", int(time.time() * 1000))
        elif j["status"] == "CLOSED":
            t.update(done=True, outcome="manual_close", r=j["r"], status="CLOSED")
        elif j["status"] == "CANCELLED":
            t.update(done=True, outcome="user_cancel", r=0.0, status="CANCELLED", triggered=False)


def handle_trade_command(state: dict[str, Any], msg: dict[str, Any], update_id: int) -> str:
    """處理 /fill /fix /partial /close /cancel /status /history，回傳要回覆的文字"""
    parts = (msg.get("text") or "").strip().split()
    cmd = parts[0].lower().split("@")[0]
    args = parts[1:]
    sigs = state.setdefault("signals", {})
    journal = state.setdefault("journal", {})
    if cmd == "/status":
        rows = []
        for code, jj in sorted(journal.items()):
            if jj.get("status") != "OPEN":
                continue
            s = sigs.get(code)
            if not s:
                continue
            j = journal_replay(s, jj["ops"])
            coin = s["symbol"].split("/")[0]
            rem = _qty_txt(j["rem_qty"], coin) if j["qty"] is not None else f"{j['rem_frac']:.0%}"
            rows.append(f"• {_sig_line(s)}\n  均價 {_fmt_price(j['avg'])}｜持倉（止損單數量）{rem}｜已實現 "
                        + (f"{j['usdt']:+,.2f} USDT／" if j["qty"] is not None else "") + f"{j['r']:+.2f}R"
                        + f"｜更新 {datetime.fromtimestamp(jj['updated'], TZ_TW):%m-%d %H:%M}")
        return "📒 <b>持倉紀錄（手動回報資料）</b>\n" + ("\n".join(rows) if rows else "目前沒有回報中的部位。")
    if cmd == "/history":
        done = [(c, jj) for c, jj in journal.items() if jj.get("status") in ("CLOSED", "CANCELLED") and c in sigs]
        done.sort(key=lambda x: x[1]["updated"], reverse=True)
        closed = [journal_replay(sigs[c], jj["ops"]) for c, jj in done if jj["status"] == "CLOSED"]
        rows = []
        for c, jj in done[:15]:
            if jj["status"] == "CANCELLED":
                rows.append(f"• {_sig_line(sigs[c])}：取消（沒進場，不算虧損）")
                continue
            j = journal_replay(sigs[c], jj["ops"])
            ex = "、".join(f"{_fmt_price(e['price'])}×{e['frac']:.0%}" for e in j["exits"])
            rows.append(f"• {_sig_line(sigs[c])}：均價 {_fmt_price(j['avg'])} → {ex}｜"
                        + (f"{j['usdt']:+,.2f} USDT／" if j["qty"] is not None else "") + f"{j['r']:+.2f}R")
        tot_r = sum(j["r"] for j in closed)
        n_cancel = sum(1 for _, jj in done if jj["status"] == "CANCELLED")
        return (f"📚 <b>歷史紀錄（手動回報，毛損益不含手續費）</b>\n結案 {len(closed)} 筆，合計 {tot_r:+.2f}R；"
                f"取消 {n_cancel} 筆（不算停損）\n" + ("\n".join(rows) if rows else "還沒有結案的紀錄。"))

    code, args, err = _find_signal(state, msg, args)
    if not code:
        return err
    s = sigs[code]
    coin = s["symbol"].split("/")[0]
    jj = journal.setdefault(code, {"ops": [], "status": "WATCH", "updated": time.time()})
    j = journal_replay(s, jj["ops"])
    head = f"{_sig_line(s)}｜手動紀錄\n"
    nums = [_num(a) for a in args]
    if any(v is None for v in nums):
        return head + "看不懂數字，請確認格式（價格、數量、百分比都要是正數）。"
    if any(v <= 0 for v in nums):
        return head + "價格、數量、百分比都必須大於 0，這次沒有記帳。"
    if j["status"] in ("CLOSED", "CANCELLED") and cmd != "/fix":
        return head + f"這筆已經{'結案' if j['status'] == 'CLOSED' else '取消'}，沒有任何變更。"
    sign = 1 if s["direction"] == "long" else -1
    op: dict[str, Any] = {"ts": time.time(), "update_id": update_id, "user": (msg.get("from") or {}).get("id")}
    if cmd in ("/fill", "/fix"):
        if not nums:
            return head + f"格式：<code>{cmd} 均價 [數量]</code>，例如 <code>{cmd} 645 2</code>"
        px, qty = nums[0], (nums[1] if len(nums) > 1 else None)
        if (px - s["sl"]) * sign <= 0:
            return head + f"均價 {_fmt_price(px)} 在止損 {_fmt_price(s['sl'])} 的另一側，請確認，這次沒有記帳。"
        if cmd == "/fill" and j["avg"] is not None:
            if abs(j["avg"] - px) < 1e-12 and (qty is None or qty == j["qty"]):
                return head + "同樣的成交已經記過了，沒有重複入帳。"
            return (head + f"已經有成交紀錄（均價 {_fmt_price(j['avg'])}，{_qty_txt(j['qty'], coin)}），不會直接覆寫。"
                    f"要更正請用 <code>/fix 均價 [數量]</code>（會保留舊紀錄）。")
        if cmd == "/fix" and j["avg"] is None:
            return head + "還沒有成交紀錄，請用 /fill。"
        op.update(op=cmd[1:], price=px, qty=qty)
    elif cmd == "/add":
        if j["avg"] is None or not j["qty"]:
            return head + "還沒有含數量的成交紀錄，請先用 <code>/fill 均價 數量</code>。"
        if j["exits"]:
            return head + "已經分批出場過，不能再補成交；要更正請用 /fix。"
        if len(nums) < 2:
            return head + "格式：<code>/add 成交價 數量</code>（掛單分批成交時，補上新成交的部分）"
        if (nums[0] - s["sl"]) * sign <= 0:
            return head + f"成交價 {_fmt_price(nums[0])} 在止損 {_fmt_price(s['sl'])} 的另一側，請確認，這次沒有記帳。"
        op.update(op="add", price=nums[0], qty=nums[1])
    elif cmd == "/partial":
        if j["avg"] is None:
            return head + "還沒有成交紀錄，請先 /fill 均價 數量。"
        if len(nums) < 2 or not 0 < nums[1] < 100:
            return head + "格式：<code>/partial 出場價 百分比</code>，百分比要大於 0、小於 100（全平請用 /close）。"
        op.update(op="partial", price=nums[0], pct=nums[1])
    elif cmd == "/close":
        if j["avg"] is None:
            return head + "還沒有成交紀錄，沒有部位可以平。沒進場想停止觀察請用 /cancel。"
        if not nums:
            return head + "格式：<code>/close 出場價</code>"
        op.update(op="close", price=nums[0])
    elif cmd == "/cancel":
        if j["avg"] is not None:
            return head + "這筆已經有部位，不能用取消代替平倉，請用 /close 或 /partial，紀錄維持不變。"
        op.update(op="cancel")
    else:
        return head + "不認得的指令。"
    before = j
    jj["ops"].append(op)
    jj["updated"] = op["ts"]
    j = journal_replay(s, jj["ops"])
    jj["status"] = j["status"]
    _sync_tracking(state, s, j)
    log_event(state, s["symbol"], s["tf"], int(op["ts"] * 1000), f"manual:{op['op']}",
              " ".join(parts[1:])[:80], s.get("sig_id", ""))
    if op["op"] == "add":
        return head + (f"➕ 補記成交 {_qty_txt(op['qty'], coin)} @ {_fmt_price(op['price'])}：均價 <code>{_fmt_price(j['avg'])}</code>，"
                       f"共 {_qty_txt(j['qty'], coin)}。止損／保護單請設 {_qty_txt(j['rem_qty'], coin)}（只算已成交的部分）。")
    if op["op"] in ("fill", "fix"):
        unit = abs(j["avg"] - s["sl"])
        r1 = (s["tp1"] - j["avg"]) * sign / unit
        r2 = (s["tp2"] - j["avg"]) * sign / unit if s.get("tp2") else None
        lev = s.get("lev") or 1
        be = be_price(j["avg"], sign > 0)
        txt = (f"{'✅ 記入成交' if op['op'] == 'fill' else '✏️ 已更正（舊紀錄保留）'}：均價 <code>{_fmt_price(j['avg'])}</code>，"
               f"{_qty_txt(j['qty'], coin)}（試算是 {_fmt_price(s['estimate'])}）\n"
               f"每 1 {coin} 初始風險 {_fmt_price(unit)}（止損 {_fmt_price(s['sl'])}）"
               + (f"，整筆 1R＝{unit * j['qty']:,.2f} USDT" if j["qty"] else "") + "\n"
               f"全數 TP1 {r1:.2f}R" + (f"｜全數 TP2 {r2:.2f}R｜各平一半 {0.5 * r1 + 0.5 * r2:.2f}R" if r2 else "")
               + f"\n保本價 {_fmt_price(be)}；若用 {lev}x 逐倉，打損約虧這筆保證金 {unit / j['avg'] * lev * 100:.2f}%")
        if before["exits"] and op["op"] == "fix":
            txt += f"\n先前的分批出場已用新均價重算：已實現 {j['r']:+.2f}R"
        return head + txt
    if op["op"] in ("partial", "close"):
        last = j["exits"][-1]
        q = (last["frac"] * j["qty"]) if j["qty"] is not None else None
        gain = (last["price"] - j["avg"]) * sign * (q if q is not None else 1)
        rem = _qty_txt(j["rem_qty"], coin) if j["qty"] is not None else f"{j['rem_frac']:.0%}"
        txt = (f"本次以 {_fmt_price(last['price'])} 平掉 "
               + (f"{q:g} {coin}，毛利 {gain:+,.2f} USDT" if q is not None else f"原部位的 {last['frac']:.0%}（沒填數量，只算 R）")
               + f"｜剩餘 {rem}\n累計 " + (f"{j['usdt']:+,.2f} USDT／" if j["qty"] is not None else "") + f"{j['r']:+.2f}R（毛，未扣費）")
        if j["status"] == "CLOSED":
            txt += "\n🏁 已結案，之後不再追蹤這筆。"
        return head + txt
    return head + "已取消這筆觀察（沒進場，不算停損），之後不再追蹤。"


def flush_outbox(state: dict[str, Any]) -> None:
    """記帳先存檔，回覆另外排隊：回覆失敗只重試回覆，不會重複記帳"""
    box = state.setdefault("outbox", [])
    while box:
        item = box[0]
        try:
            send_telegram_text(item["text"], reply_to=item.get("reply_to"))
        except Exception as exc:
            item["tries"] = item.get("tries", 0) + 1
            print(f"[回覆失敗，下次再送] {_redact(str(exc))[:100]}")
            if item["tries"] >= 5:
                box.pop(0)
            break
        box.pop(0)
    save_state(state)


def check_telegram_check_command(state: dict[str, Any]) -> str | None:
    """讀取 /check 指令；只認指定 chat、只認近期訊息；offset 存在狀態檔，不會重覆觸發"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return None
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
        params = {"timeout": 0, "allowed_updates": json.dumps(["message"])}
        if state.get("tg_offset"):
            params["offset"] = state["tg_offset"]
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        updates = resp.json().get("result", [])
        if not updates:
            flush_outbox(state)  # 上次沒送出的回覆
            return None

        trigger_msg = None
        now = time.time()
        done_ids = state.setdefault("processed_updates", [])
        for u in updates:
            if u["update_id"] in done_ids:  # Telegram 重送同一個更新 → 不再處理
                continue
            done_ids.append(u["update_id"])
            msg = u.get("message") or {}
            if str(msg.get("chat", {}).get("id", "")) != str(TELEGRAM_CHAT_ID):
                continue
            text = (msg.get("text") or "").strip()
            cmd = text.lower().split()[0].split("@")[0] if text else ""
            age = now - float(msg.get("date", 0))
            if cmd in ("/check", "/stats") and age <= CHECK_MAX_AGE_MIN * 60:
                trigger_msg = text
            elif cmd in TRADE_CMDS and age <= TRADE_CMD_MAX_AGE_H * 3600:
                try:
                    reply = handle_trade_command(state, msg, u["update_id"])
                except Exception as exc:
                    reply = f"這個指令處理失敗，沒有記帳：{html.escape(str(exc)[:80])}"
                print(f"[手動紀錄] {text} → {re.sub(r'<[^>]+>', '', reply)[:120]}")
                state.setdefault("outbox", []).append({"text": reply, "reply_to": msg.get("message_id")})
        state["processed_updates"] = done_ids[-500:]
        state["tg_offset"] = max(u["update_id"] for u in updates) + 1
        save_state(state)  # 先把記帳存檔，再送回覆
        flush_outbox(state)
        return trigger_msg
    except Exception as exc:
        print(f"[Telegram 收訊檢查失敗] {_redact(str(exc))}")
        return None


def _tg_post(method: str, **kwargs: Any) -> dict[str, Any]:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    for attempt in range(1, 5):
        try:
            resp = requests.post(url, timeout=30, **kwargs)
        except requests.exceptions.RequestException as exc:  # 連線被重置、逾時等網路問題 → 等一下再試
            if attempt == 4:
                raise RuntimeError(f"Telegram {method} 網路連線失敗（已重試 4 次）: {type(exc).__name__}") from None
            print(f"[Telegram 重試 {attempt}/4] {type(exc).__name__}")
            time.sleep(3 * attempt)
            continue
        if resp.status_code == 429:
            wait = int(resp.json().get("parameters", {}).get("retry_after", 5))
            time.sleep(wait + 1)
            continue
        if resp.status_code >= 500 and attempt < 4:
            time.sleep(3 * attempt)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"Telegram {method} 失敗 {resp.status_code}: {resp.text[:150]}")
        return resp.json().get("result") or {}
    raise RuntimeError(f"Telegram {method} 被限流")


def send_telegram_text(text: str, reply_to: int | None = None) -> None:
    """reply_to：回覆在原本那則訊號訊息底下，方便對照是哪一筆"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[模擬文字推播]\n" + text)
        return
    body: dict[str, Any] = {
        "chat_id": TELEGRAM_CHAT_ID, "text": text[:4000], "parse_mode": "HTML", "disable_web_page_preview": True,
    }
    if reply_to:
        body["reply_parameters"] = {"message_id": reply_to, "allow_sending_without_reply": True}
    _tg_post("sendMessage", json=body)


SPLIT_MESSAGES = os.getenv("SPLIT_MESSAGES", "0") == "1"  # 1＝內容太長時拆成兩則（舊行為）；預設一律一則
# 太長時依序刪掉的段落（越前面越先刪），保留方向、點位、資格、失效價等核心資訊
CAPTION_DROP_ORDER = (
    "歷史參考", "規則評分明細", "反向風險", "AI 分析", "以上為 AI", "關鍵位", "OB/FVG", "情境", "報酬試算", "結構",
    "確認後重算", "大週期", "建議倍率", "槓桿", "AI 評分", "止損距離", "現價", "斐波那契", "型態",
)


def _visible_len(text: str) -> int:
    """Telegram 計算長度時不含 HTML 標籤，&lt; 之類算 1 個字"""
    return len(html.unescape(re.sub(r"<[^>]+>", "", text)))


def fit_caption(text: str, limit: int = 1024) -> str:
    """把訊息塞進一張圖的說明：先縮短 AI 分析，再依 CAPTION_DROP_ORDER 刪掉次要段落（可展開區塊的標籤會保持成對）"""
    if text.rstrip().endswith("</blockquote>"):
        inner = fit_caption(text.rstrip()[: -len("</blockquote>")].rstrip("\n"), limit)
        return inner + ("\n</blockquote>" if "<blockquote" in inner else "")
    blocks: list[list[str]] = []
    for line in text.split("\n"):  # 縮排行（情境的 ①②③、倉位提醒）跟著上一段
        if blocks and (line.startswith("  ") or not line.strip()):
            blocks[-1].append(line)
        else:
            blocks.append([line])
    join = lambda bs: "\n".join("\n".join(b) for b in bs)
    for b in blocks:  # AI 分析先縮短
        if "AI 分析" in b[0] and _visible_len(b[0]) > 120:
            plain = html.unescape(re.sub(r"<[^>]+>", "", b[0]))
            b[0] = "• <b>AI 分析</b>：" + html.escape(plain.split("：", 1)[-1][:100]) + "…"
    for key in CAPTION_DROP_ORDER:
        if _visible_len(join(blocks)) <= limit:
            break
        blocks = [b for b in blocks if key not in b[0]]
    out = join(blocks)
    while _visible_len(out) > limit and "\n" in out:  # 還是太長：從最後一行往前刪
        out = out.rsplit("\n", 1)[0]
    return out


def send_telegram_photo(
    image_bytes: bytes, caption: str, extra_text: str = "", reply_to: int | None = None
) -> int | None:
    """預設一張圖一則訊息：超過 Telegram 1024 字上限就精簡內容；SPLIT_MESSAGES=1 才拆成兩則"""
    full = caption + ("\n" + extra_text if extra_text else "")
    if _visible_len(full) <= 1024:
        use_caption, rest = full, ""
    elif not SPLIT_MESSAGES:
        use_caption, rest = fit_caption(full), ""
    else:
        use_caption, rest = fit_caption(caption), full
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[模擬推播] 未設定 Telegram（{_visible_len(use_caption)} 字），訊息內容如下：\n" + use_caption)
        return None
    def _send(cap: str) -> dict[str, Any]:
        return _tg_post(
            "sendPhoto",
            data={
                "chat_id": TELEGRAM_CHAT_ID, "caption": cap, "parse_mode": "HTML",
                **({"reply_parameters": json.dumps({"message_id": reply_to, "allow_sending_without_reply": True})}
                   if reply_to else {}),
            },
            files={"photo": ("chart.png", image_bytes, "image/png")},
        )
    try:
        result = _send(use_caption)
    except RuntimeError as exc:  # 舊版 Telegram 不認得可展開區塊 → 改成一般引用／純文字再送
        if " 400" not in str(exc) or "<blockquote" not in use_caption:
            raise
        try:
            result = _send(use_caption.replace("<blockquote expandable>", "<blockquote>"))
        except RuntimeError:
            result = _send(re.sub(r"</?blockquote[^>]*>", "", use_caption))
    if rest:
        try:  # 圖已經發出去了，補充文字失敗不要讓整筆重來（避免重複推播）
            send_telegram_text(rest, reply_to=result.get("message_id"))
        except Exception as exc:
            print(f"[Telegram 補充文字失敗] {_redact(str(exc))}")
    return result.get("message_id")


def _safe_join_lines(header: str, lines: list[str], max_len: int = 3900) -> str:
    out = header
    for line in lines:
        if len(out) + len(line) + 1 > max_len:
            out += "\n...(訊息過長，其餘省略)"
            break
        out += line + "\n"
    return out.rstrip()


# -------------------- 掃描時機 --------------------
def nothing_new(state: dict[str, Any], symbol: str, tf: str, now_ms: int | None = None) -> bool:
    """
    不用抓資料就能判斷「這個週期沒有新的已收盤 K 線」：
    依時鐘推算最新一根已收盤 K 線的開盤時間，已經掃過（或收盤太久、反正不會掃）就直接略過，省下 API 呼叫。
    """
    tf_ms = TF_MINUTES_MAP.get(tf, 30) * 60_000
    now_ms = now_ms or int(time.time() * 1000)
    last_open = now_ms // tf_ms * tf_ms - tf_ms
    if (state["scanned"].get(f"{symbol}|{tf}") or 0) >= last_open:
        return True
    age_min = (now_ms - (last_open + tf_ms)) / 60_000
    return age_min > max(60, min(tf_ms // 60_000, 180)) + 5  # 和 should_scan 同一個時限（多留 5 分鐘誤差）


def should_scan(state: dict[str, Any], df: pd.DataFrame, symbol: str, tf: str) -> bool:
    """
    最新一根「已收盤」K 棒還沒掃過、而且收盤不久，才掃描。
    用「記住掃過哪根」取代舊版的 28 分鐘窗口 → 排程晚跑也不會漏，同一根也不會重掃。
    """
    last_ts = int(df["timestamp"].iloc[-1])
    if state["scanned"].get(f"{symbol}|{tf}") == last_ts:
        return False
    tf_min = TF_MINUTES_MAP.get(tf, 30)
    close_dt = df["dt"].iloc[-1] + pd.Timedelta(minutes=tf_min)
    age_min = (pd.Timestamp.now(tz="UTC") - close_dt).total_seconds() / 60
    max_age = max(60, min(tf_min, 180))  # 30m/1h：60 分鐘內；4h/1d：3 小時內
    return age_min <= max_age



# -------------------- 追蹤已推播的訊號 --------------------
MONITOR_TF = {"15m": "5m", "30m": "5m", "1h": "5m", "2h": "15m", "4h": "15m", "1d": "1h"}
NOTIFY_EVENTS = set(os.getenv("NOTIFY_EVENTS", "broken,tp1,target,review,protect_exit").split(","))  # 型態破壞＋止盈  # 想多收通知可加 triggered,expired,stop,target
MAX_TRACK_BARS = int(os.getenv("MAX_TRACK_BARS", "30"))  # 進場後最多追蹤幾根訊號週期 K 線


STATUS_TEXT = {"WAITING": "觀察", "PENDING": "待確認", "CONFIRMED": "確認", "ACTIVE": "持倉",
               "CANCELLED": "取消", "CLOSED": "結束"}


def _step_trade(t: dict[str, Any], ts: int, high: float, low: float, close: float | None = None) -> list[tuple[str, str]]:
    """
    單根 K 線推進一筆交易（即時追蹤與回測共用）。同一根同時碰到兩個價位，一律採對你不利的判定。
    生命週期（第二版報告 07）：WAITING → PENDING（條件掛單到價、等確認）→ ACTIVE（成交）→ CLOSED；未成交結束＝CANCELLED
    失效價 ≠ 硬止損（報告 04）：
      未成交＋收盤越過失效價 → 取消；已成交＋收盤越過失效價 → 以收盤價出場；已成交＋碰到硬止損 → 止損
    條件掛單到價只會變 PENDING，不會自動成交（避免確認前就成交）。
    """
    ev: list[tuple[str, str]] = []
    long_ = t["direction"] == "long"
    entry, sl0, tp1, tp2 = t["entry"], t["stop_loss"], t["take_profit"], t.get("take_profit2")
    inv = t.get("invalid_px")
    risk = abs(entry - sl0) or 1e-12
    up = lambda px: high >= px
    dn = lambda px: low <= px
    hit_adverse = (lambda px: dn(px)) if long_ else (lambda px: up(px))
    hit_favor = (lambda px: up(px)) if long_ else (lambda px: dn(px))
    # 收盤「剛好等於」失效價也算越過（報告：邊界一律取消）
    closed_beyond_inv = inv is not None and close is not None and ((close <= inv) if long_ else (close >= inv))
    t.setdefault("status", "ACTIVE" if t["triggered"] else "WAITING")

    def finish(outcome: str, r: float) -> None:
        t.update(done=True, outcome=outcome, r=r, closed_ms=ts,
                 status="CLOSED" if t.get("triggered") else "CANCELLED")

    if not t["triggered"]:
        conditional = t["entry_type"] == "條件掛單"
        hit_entry = hit_favor(entry) if t["entry_type"] == "突破掛單" else hit_adverse(entry)
        limit_fill = hit_entry and not conditional  # 一般限價單盤中碰到就算成交（之後同根收盤失效→以收盤出場）
        if (hit_adverse(sl0) and t["entry_type"] in ("條件掛單", "突破掛單")
                and not (t["entry_type"] == "突破掛單" and hit_entry)) or (closed_beyond_inv and not limit_fill):
            why = (f"收盤{'跌破' if long_ else '突破'}失效價 {_fmt_price(inv)}" if closed_beyond_inv
                   else f"價格直接{'跌破' if long_ else '突破'} {_fmt_price(sl0)}")
            ev.append(("broken", f"還沒進場就{why}，策略失效，這筆計畫取消。"))
            finish("broken", 0.0)
            return ev
        cpx = t.get("cancel_px") or tp1
        if hit_favor(cpx) and not hit_entry:
            ev.append(("cancel", f"還沒成交就先到 {_fmt_price(cpx)}，計畫取消、重新分析。"))
            finish("cancel", 0.0)
            return ev
        if hit_entry and conditional:
            if t["status"] != "PENDING":
                t["status"] = "PENDING"
                ev.append(("pending", f"價格到觀察區 {_fmt_price(entry)}，等待反轉確認（尚未成交）。"))
        elif hit_entry:
            t.update(triggered=True, triggered_ms=ts, status="ACTIVE")
            ev.append(("triggered", f"價格到入場價 {_fmt_price(entry)}，已成交。"))
            if hit_adverse(sl0):
                ev.append(("stop", f"成交後同一根 K 線內就打到止損 {_fmt_price(sl0)}。"))
                finish("loss", -1.0)
            elif closed_beyond_inv and INVALID_EXIT and not (t["entry_type"] == "回踩限價" and ENTRY_STYLE == "limit"):
                r = (close - entry) / risk * (1 if long_ else -1)
                ev.append(("broken", f"成交後同一根收盤就越過失效價 {_fmt_price(inv)}，以收盤價出場（{r:+.2f}R）。"))
                finish("invalid_exit", r)
            return ev
        if ts >= t["expire_ms"]:
            ev.append(("expired", f"到有效時間都沒{'確認' if conditional else '成交'}，計畫作廢。"))
            finish("expired", 0.0)
        return ev

    be = t.get("be_px") or entry
    r1 = abs(tp1 - entry) / risk
    sign = 1 if long_ else -1
    r_at = lambda px: (px - entry) / risk * sign
    lock_px = lambda lock_r: be if lock_r <= 0 else entry + sign * lock_r * risk

    def arm_protection() -> None:
        """這根K線順勢最遠走到幾R；到了觸發門檻就把保護價往有利方向移（只會越移越安全）"""
        fav = high if long_ else low
        t["mfe"] = max(t.get("mfe", 0.0), r_at(fav))
        for trig, lock_r in PROTECT_STEPS:
            if t["mfe"] >= trig and lock_r > t.get("prot_lock", -1e9):
                px = lock_px(lock_r)
                if t.get("tp1_hit") and r_at(px) <= r_at(t.get("rem_px") or be):
                    continue  # 已經比保本好的就不用動
                t.update(prot_lock=lock_r, prot_px=px)
                if t.get("tp1_hit"):
                    t["rem_px"] = px
                what = "保本（含手續費）" if lock_r <= 0 else f"鎖 +{lock_r:g}R"
                ev.append(("protect", f"已順勢走到 +{trig:g}R（{_fmt_price(entry + sign * trig * risk)}），"
                                      f"{'剩餘倉位' if t.get('tp1_hit') else ''}止損移到 {_fmt_price(px)}＝{what}；回到這裡就套保出場。"))

    if not t.get("tp1_hit"):
        prot = t.get("prot_px")
        if prot is not None and hit_adverse(prot):  # 上一根已啟動保護，這根回到保護價
            r = r_at(prot)
            ev.append(("protect_exit", f"回到套保價 {_fmt_price(prot)}，依先前的建議套保出場（約 {r:+.2f}R，未扣費）。"))
            finish("protect", r)
            return ev
        if hit_adverse(sl0):
            if hit_favor(tp1):
                t["ambiguous"] = True  # 同根碰到止損與止盈，先後無法判斷
            ev.append(("stop", f"打到止損 {_fmt_price(sl0)}" + ("（同根也碰到止盈、先後不明：先以止損計並標記待查）" if hit_favor(tp1) else "") + "。"))
            finish("loss", -1.0)
        elif hit_favor(tp1):
            if tp2 and 0 < TP1_CLOSE_PCT < 1:
                t.update(tp1_hit=True, tp1_ms=ts, realized=TP1_CLOSE_PCT * r1)
                ev.append(("tp1", f"到 TP1 {_fmt_price(tp1)}，平倉 {TP1_CLOSE_PCT:.0%}，剩餘止損移到保本 {_fmt_price(be)}。"))
            else:
                ev.append(("target", f"達到止盈 {_fmt_price(tp1)}。"))
                t["tp1_ms"] = ts
                finish("win", r1)
        elif closed_beyond_inv and INVALID_EXIT:
            r = (close - entry) / risk * (1 if long_ else -1)
            ev.append(("broken", f"已成交，但收盤{'跌破' if long_ else '突破'}失效價 {_fmt_price(inv)}，"
                                 f"策略失效，依規則以收盤價 {_fmt_price(close)} 出場（{r:+.2f}R）。"))
            finish("invalid_exit", r)
        if not t.get("done") and not t.get("tp1_hit"):
            arm_protection()
        elif t.get("tp1_hit") and t.get("prot_px") is not None and r_at(t["prot_px"]) > r_at(be):
            t["rem_px"] = t["prot_px"]  # 先前鎖的價位比保本好，剩餘倉位沿用
        return ev
    r2 = abs(tp2 - entry) / risk
    rem = t.get("rem_px") or be
    if hit_adverse(rem):
        if hit_favor(tp2):
            t["ambiguous"] = True
        locked = rem != be
        ev.append(("protect_exit" if locked else "be",
                   f"剩餘倉位回到{'保護價' if locked else '保本'} {_fmt_price(rem)} 出場"
                   f"（整筆約 {t['realized'] + (1 - TP1_CLOSE_PCT) * r_at(rem):+.2f}R，未扣費）。"))
        finish("win_partial", t["realized"] + (1 - TP1_CLOSE_PCT) * r_at(rem))
    elif hit_favor(tp2):
        ev.append(("target", f"達到 TP2 {_fmt_price(tp2)}，全部出場。"))
        finish("win", t["realized"] + (1 - TP1_CLOSE_PCT) * r2)
    else:
        arm_protection()
    return ev


def _evaluate_signal(
    sig: dict[str, Any], candles: list[list[float]], now_ms: int, mtf_ms: int | None = None
) -> list[tuple[str, str]]:
    """
    依序走過訊號之後的小週期 K 線，回傳事件，並更新 sig 的狀態。
    mtf_ms＝小週期長度：還沒收盤的小 K 線不處理（下次再看）；
    「收盤越過失效價」只在訊號週期（例如 4H）收盤那一刻判斷，不用 15 分 K 的收盤。
    """
    events: list[tuple[str, str]] = []
    tf_ms = TF_MINUTES_MAP.get(sig["tf"], 30) * 60_000
    sig.setdefault("expire_ms", now_ms)
    for ts, _o, high, low, close, *_ in candles:
        if ts < sig["signal_close_ms"] or ts <= sig.get("last_ms", -1):
            continue
        if mtf_ms and ts + mtf_ms > now_ms:
            break
        sig["last_ms"] = ts
        bar_close = close if not mtf_ms or (ts + mtf_ms - sig["signal_close_ms"]) % tf_ms == 0 else None
        events += _step_trade(sig, ts, high, low, bar_close)
        if sig.get("done"):
            return events
    start = sig.get("triggered_ms") or sig["signal_close_ms"]
    if sig["triggered"] and now_ms - start > MAX_TRACK_BARS * tf_ms:
        events.append(("timeout", "追蹤時間到，未碰到止損或止盈，停止追蹤。"))
        sig.update(done=True, outcome="timeout", r=sig.get("realized", 0.0), status="CLOSED")
    elif not sig["triggered"] and now_ms >= sig["expire_ms"]:
        events.append(("expired", f"到有效時間都沒碰到入場價 {_fmt_price(sig['entry'])}，計畫作廢。"))
        sig.update(done=True, outcome="expired", r=0.0, status="CANCELLED")
    return events


FIB_ORDER = (1.0, 0.786, 0.618, 0.5, 0.382, 0.236, 0.0)


def _fib_label(sig: dict[str, Any], px: float) -> str:
    """價格旁邊附上最接近的斐波那契位（例：0.382（694.82））"""
    fib = sig.get("fib") or {}
    if not fib:
        return _fmt_price(px)
    k, v = min(fib.items(), key=lambda kv: abs(kv[1] - px))
    risk = abs(sig["entry"] - sig["stop_loss"]) or 1
    return f"{k}（{_fmt_price(v)}）" if abs(v - px) <= 0.15 * risk else _fmt_price(px)


def _review_trigger(sig: dict[str, Any]) -> tuple[float, str]:
    """檢查門檻：往止盈方向的第二個斐波那契位（例：0.618 進場 → 0.382）；沒有斐波那契就 +1R"""
    long_ = sig["direction"] == "long"
    e = sig["entry"]
    fib = sig.get("fib") or {}
    ahead = sorted((v, k) for k, v in fib.items() if (v > e * 1.0005 if long_ else v < e * 0.9995) and float(k) < 1)
    if not long_:
        ahead = ahead[::-1]
    if ahead:
        v, k = ahead[1] if len(ahead) > 1 else ahead[0]
        return v, f"{k}（{_fmt_price(v)}）"
    px = e + (1 if long_ else -1) * abs(e - sig["stop_loss"])
    return px, f"+1R（{_fmt_price(px)}）"


def _review_rules(sig: dict[str, Any], df: pd.DataFrame, giveback: float, htf: str) -> list[str]:
    """程式先列出的風險訊號（也會交給 AI 參考）"""
    long_ = sig["direction"] == "long"
    seg = df.tail(PLOT_BARS).reset_index(drop=True)
    n = len(seg)
    close = float(seg["close"].iloc[-1])
    after = seg.index[seg["timestamp"] >= sig["signal_close_ms"]]
    start = int(after[0]) if len(after) else max(0, n - 10)
    out: list[str] = []
    H, L = seg["high"].to_numpy(float), seg["low"].to_numpy(float)
    highs, lows = swing_pivots(H, L)
    piv = [i for i in (lows if long_ else highs) if i >= start]
    if piv:
        p = piv[-1]
        lvl = L[p] if long_ else H[p]
        if (close < lvl) if long_ else (close > lvl):
            out.append(f"收盤{'跌破' if long_ else '突破'}進場後的回檔{'低' if long_ else '高'}點 {_fmt_price(lvl)}（結構轉{'弱' if long_ else '強'}）")
    rev = check_reversal(seg, not long_, max(0, start - 5), max(start, n - 3))
    if rev:
        out.append("出現反向 K 線訊號：" + "、".join(rev))
    if giveback >= 0.75:
        out.append(f"已回吐 {giveback:.0%} 的浮盈")
    if (close < sig["entry"]) if long_ else (close > sig["entry"]):
        out.append("收盤回到進場價另一側")
    if (long_ and htf == "down") or (not long_ and htf == "up"):
        out.append(f"大週期 {HTF_MAP.get(sig['tf'], '')} 轉為{HTF_TEXT[htf]}")
    return out


def review_position(
    state: dict[str, Any], sig: dict[str, Any], exchange: ccxt.Exchange, fallback_exchange: ccxt.Exchange | None
) -> tuple[str, bool]:
    """
    持倉檢查：順勢走到門檻後回吐過半 → 讓 AI（沒有 AI 就用程式規則）判斷 hold／protect／exit。
    回傳 (要發的 Telegram 文字, 是否結束追蹤)；判斷續抱或風險不高就回傳空字串（不通知）。
    """
    if not REVIEW_ON or sig.get("reviews", 0) >= REVIEW_MAX:
        return "", False
    long_ = sig["direction"] == "long"
    sign = 1 if long_ else -1
    e = sig["entry"]
    risk = abs(e - sig["stop_loss"]) or 1e-12
    best = e + sign * sig.get("mfe", 0.0) * risk
    trig_px, trig_lab = _review_trigger(sig)
    if (best < trig_px) if long_ else (best > trig_px):
        return "", False  # 還沒走到門檻，不用檢查
    df = add_indicators(fetch_ohlcv(exchange, sig["symbol"], sig["tf"], limit=CANDLE_LIMIT, fallback_exchange=fallback_exchange))
    bar_ms = int(df["timestamp"].iloc[-1])
    if bar_ms <= sig.get("last_review_bar", -1):
        return "", False  # 同一根訊號週期 K 線只檢查一次
    close = float(df["close"].iloc[-1])
    giveback = (best - close) * sign / ((best - e) * sign or 1e-12)
    if giveback < max(REVIEW_GIVEBACK, sig.get("last_giveback", -1) + 0.2):
        return "", False
    htf = get_htf_trend(exchange, fallback_exchange, sig["symbol"], sig["tf"], {})
    rules = _review_rules(sig, df, giveback, htf)
    cur_stop = sig.get("rem_px") or sig.get("prot_px") or (sig.get("be_px") if sig.get("tp1_hit") else None) or sig["stop_loss"]
    fib = sig.get("fib") or {}
    decision, risk_score, reason, prot_raw = "", 0, "", None
    if GEMINI_API_KEY and FIB_USE_AI:
        try:
            plot = df.tail(PLOT_BARS).reset_index(drop=True)
            idx = lambda ms: int((plot["timestamp"] - ms).abs().idxmin()) if ms else 0
            fib_draw = {"levels": {float(k): v for k, v in fib.items()}, "a_bar": idx(sig.get("a_ms")), "b_bar": idx(sig.get("b_ms"))} if fib else None
            with _render_lock:
                chart = render_chart_png(df, sig["symbol"], sig["tf"], entry=e, stop_loss=cur_stop, take_profit=sig["take_profit"],
                                         fib=fib_draw, dpi=CHART_DPI_AI, take_profit2=sig.get("take_profit2"))
            recent = df.tail(15)[["dt", "open", "high", "low", "close", "volume"]].copy()
            recent["dt"] = recent["dt"].dt.tz_convert(TZ_TW).dt.strftime("%m-%d %H:%M")
            prompt = f"""你是加密貨幣交易的持倉風控官。這筆 {sig['symbol']} ({timeframe_label(sig['tf'])}) {'做多' if long_ else '做空'}已成交：
入場 {_fmt_price(e)}，目前止損 {_fmt_price(cur_stop)}，止盈1 {_fmt_price(sig['take_profit'])}，止盈2 {_fmt_price(sig.get('take_profit2') or sig['take_profit'])}，
{'已到 TP1 並平一半' if sig.get('tp1_hit') else '還沒到 TP1'}。成交後最遠走到 {_fmt_label(sig, best)}，現在收盤 {_fmt_label(sig, close)}，回吐了 {giveback:.0%} 的浮盈。
斐波那契位：{'、'.join(f'{k}={_fmt_price(v)}' for k, v in sorted(fib.items(), key=lambda kv: float(kv[0]))) or '無'}。
大週期 {HTF_MAP.get(sig['tf'], '')}：{HTF_TEXT.get(htf, '不明確')}。程式偵測到的風險訊號：{'；'.join(rules) or '無'}。
最近 15 根 K 線（UTC+8）：
{recent.round(5).to_string(index=False)}

請判斷這筆單接下來怎麼處理，三選一：
- hold：回落屬正常回檔，結構沒壞，續抱、止損不動
- protect：有轉弱跡象但還沒確認反轉，建議把止損移到某個斐波那契位（必須在現價的{'下' if long_ else '上'}方、比目前止損更安全）
- exit：結構已經轉{'空' if long_ else '多'}或很可能打到止損，建議現在出場
risk_score 1～10 = 這筆單接下來虧損或反轉的風險（不是勝率）。

只回傳純 JSON：
{{"decision": "hold" 或 "protect" 或 "exit", "protect_level": "斐波那契比例（例 0.5）或價格，hold/exit 填空字串",
  "risk_score": 整數, "reason": "2 句以內繁體中文，說明依據"}}"""
            rv = _call_gemini([{"text": prompt}, {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(chart).decode("utf-8")}}])
            decision = str(rv.get("decision") or "").strip().lower()
            risk_score = max(0, min(10, _to_int(rv.get("risk_score"), 0)))
            reason = str(rv.get("reason") or "")[:160]
            prot_raw = rv.get("protect_level")
        except Exception as exc:
            print(f"[持倉檢查] AI 失敗，改用規則判斷: {_redact(str(exc))[:100]}")
            decision = ""
    if decision not in ("hold", "protect", "exit"):  # 沒有 AI 或 AI 失敗：程式規則
        k = len(rules)
        decision = "exit" if k >= 3 else "protect" if k == 2 else "hold"
        risk_score = min(10, 3 + 2 * k)
        reason = "（程式規則判斷）" + ("；".join(rules) if rules else "沒有明顯轉弱訊號")
    # 套保價：AI 給的斐波那契位或價格；不合理就用「現價和目前止損之間、最靠近現價的斐波那契位」
    prot_px = None
    if decision == "protect":
        raw = str(prot_raw or "").strip()
        cand = fib.get(raw) if raw in fib else _to_float(raw)
        if cand is not None and len(raw) <= 5 and raw.replace(".", "").isdigit() and float(raw) <= 1 and fib:
            cand = fib.get(f"{float(raw):g}", cand)
        safer = lambda px: (cur_stop < px < close) if long_ else (close < px < cur_stop)
        if cand is None or not safer(cand):
            options = sorted((v for v in fib.values() if safer(v)), key=lambda v: abs(close - v))
            cand = options[0] if options else (sig.get("be_px") if sig.get("be_px") and safer(sig["be_px"]) else None)
        prot_px = cand
        if prot_px is None:
            decision = "exit" if risk_score >= REVIEW_ALERT_RISK else "hold"
    sig.update(reviews=sig.get("reviews", 0) + 1, last_review_bar=bar_ms, last_giveback=giveback)
    log_event(state, sig["symbol"], sig["tf"], bar_ms, f"review:{decision}", f"風險 {risk_score}/10 {reason}", sig.get("sig_id", ""))
    print(f"[持倉檢查] {sig['symbol']} {sig['tf']} 回吐 {giveback:.0%} → {decision} 風險 {risk_score}/10")
    if decision == "hold" or risk_score < REVIEW_ALERT_RISK or "review" not in NOTIFY_EVENTS:
        return "", False  # 判斷沒事就不打擾
    head = (f"⚠️ <b>持倉檢查｜{html.escape(sig['symbol'])} ({sig['tf']})</b> {'做多' if long_ else '做空'}\n"
            f"成交後走到 {_fmt_label(sig, best)}，現在收在 {_fmt_price(close)}（回吐 {giveback:.0%}）。\n")
    why = f"原因：{html.escape(reason)}\n反轉風險 {risk_score}/10"
    if decision == "protect":
        sig["prot_px"] = prot_px
        if sig.get("tp1_hit"):
            sig["rem_px"] = prot_px
        return (head + f"🛡️ 建議套保：把止損從 {_fmt_price(cur_stop)} 移到 <code>{_fmt_price(prot_px)}</code>"
                + (f"（斐波那契 {_fib_label(sig, prot_px).split('（')[0]}）" if "（" in _fib_label(sig, prot_px) else "") + "\n" + why + "\n之後回到這個價位我會再通知你。"), False
    r_now = (close - e) / risk * sign
    total = (sig.get("realized", 0.0) + (1 - TP1_CLOSE_PCT) * r_now) if sig.get("tp1_hit") else r_now
    sig.update(done=True, outcome="ai_exit", r=total, status="CLOSED", closed_ms=bar_ms)
    return (head + f"🚪 建議出場：以現價約 <code>{_fmt_price(close)}</code> 出場（整筆約 {total:+.2f}R，未扣費）\n" + why
            + "\n這筆我之後不再追蹤。"), True


def _fmt_label(sig: dict[str, Any], px: float) -> str:
    lab = _fib_label(sig, px)
    return lab if "（" in lab else _fmt_price(px)


def monitor_active_signals(
    state: dict[str, Any], exchange: ccxt.Exchange, fallback_exchange: ccxt.Exchange | None
) -> None:
    active: dict[str, Any] = state.get("active", {})
    if not active:
        return
    now_ms = int(time.time() * 1000)
    icons = {"triggered": "🔔 已成交", "broken": "⚠️ 型態破壞", "expired": "⌛ 計畫作廢", "cancel": "🚫 計畫取消",
             "stop": "❌ 打到止損", "target": "✅ 達到止盈", "tp1": "🎯 到 TP1", "be": "🟰 保本出場",
             "pending": "👀 到觀察區", "protect": "🛡️ 啟動保護", "protect_exit": "🛡️ 套保出場"}
    for sid in list(active):
        sig = active[sid]
        mtf = MONITOR_TF.get(sig["tf"], "5m")
        candles = None
        for ex in (exchange, fallback_exchange):
            if ex is None:
                continue
            try:
                candles = ex.fetch_ohlcv(sig["symbol"], timeframe=mtf, since=sig["signal_close_ms"], limit=1000)
                break
            except Exception as exc:
                print(f"[追蹤] {sig['symbol']} {sig['tf']} 抓 {mtf} K 線失敗: {_redact(str(exc))[:100]}")
        if candles is None:
            continue
        events = _evaluate_signal(sig, candles, now_ms, TF_MINUTES_MAP.get(mtf, 5) * 60_000)
        for ev, detail in events:
            log_event(state, sig["symbol"], sig["tf"], sig.get("last_ms"), ev, detail, sig.get("sig_id", ""))
        if ONE_AT_A_TIME and any(ev == "triggered" for ev, _ in events) and sig.get("entry_type") == "回踩限價":
            # 一次只拿一筆（回測依據）：同幣同週期還沒成交的其他限價單撤掉，並提醒你去交易所撤單
            for oid, o in active.items():
                if (oid != sid and o.get("symbol") == sig["symbol"] and o.get("tf") == sig["tf"] and not o.get("triggered")
                        and not o.get("done") and o.get("entry_type") == "回踩限價"):
                    o.update(done=True, outcome="cancel", r=0.0, status="CANCELLED")
                    log_event(state, o["symbol"], o["tf"], sig.get("last_ms"), "cancel", "另一張限價單已成交，這張撤掉", o.get("sig_id", ""))
                    send_telegram_text(
                        f"🚫 <b>請撤掉這張限價單</b>｜{html.escape(o['symbol'].split(':')[0])} {o['tf']}"
                        f"{(' ' + o['code']) if o.get('code') else ''}\n"
                        f"限價 <code>{_fmt_price(o['entry'])}</code> 還沒成交，但同幣同週期的"
                        f"{(' ' + sig['code'] + ' ') if sig.get('code') else '另一張單'}已經成交。一次只拿一筆，這張請到交易所撤單。",
                        reply_to=o.get("msg_id"))
        last_px = candles[-1][4] if candles else None
        dir_txt = "做多" if sig["direction"] == "long" else "做空"
        done = bool(sig.get("done"))
        # 只通知「型態破壞」；觸發、作廢、止損、止盈只在背景處理（解除冷卻），不發 Telegram
        shown = [(ev, d) for ev, d in events if ev in NOTIFY_EVENTS]
        for ev, detail in events:
            print(f"[追蹤] {sig['symbol']} {sig['tf']} {ev}: {detail}")
        if shown:
            last_ev = shown[-1][0]  # 同一輪有多個事件就合併成一則，標題用最後的結果
            extra = ""
            if last_ev in ("stop", "target", "tp1", "protect", "protect_exit", "be"):
                if last_ev == "stop":
                    px = sig["stop_loss"]
                elif last_ev in ("protect", "protect_exit", "be"):
                    px = sig.get("rem_px") or sig.get("prot_px") or sig.get("be_px") or sig["entry"]
                elif last_ev == "target" and sig.get("tp1_hit") and sig.get("take_profit2"):
                    px = sig["take_profit2"]
                else:
                    px = sig["take_profit"]
                pct = (px - sig["entry"]) / sig["entry"] * (1 if sig["direction"] == "long" else -1) * 100
                lab = "保護價離入場" if last_ev == "protect" else "這段價差"
                extra = f"\n{lab} {pct:+.2f}%（{sig.get('lev', 1)}x 約 {pct * sig.get('lev', 1):+.0f}% 保證金）"
                if last_ev == "target" and sig.get("r") is not None:
                    extra += f"，整筆約 {sig['r']:+.2f}R（未扣費）"
            now_txt = f"\n目前價格 {_fmt_price(last_px)}" if last_px else ""
            text = (
                f"{icons[last_ev]}｜<b>{html.escape(sig['symbol'])} ({sig['tf']})</b>\n"
                f"{html.escape(str(sig.get('pattern') or ''))} {dir_txt}：{''.join(d for _, d in shown)}{extra}{now_txt}"
            )
            send_telegram_text(text, reply_to=sig.get("msg_id"))
        if not done and sig.get("triggered"):
            try:
                alert, done = review_position(state, sig, exchange, fallback_exchange)
                if alert:
                    send_telegram_text(alert, reply_to=sig.get("msg_id"))
            except Exception as exc:
                print(f"[持倉檢查] {sig['symbol']} {sig['tf']} 失敗: {_redact(str(exc))[:120]}")
        if done:
            tf_ms = TF_MINUTES_MAP.get(sig["tf"], 30) * 60_000
            fee_r = 2 * FEE_PCT / 100 * sig["entry"] / (abs(sig["entry"] - sig["stop_loss"]) or 1e-12)
            filled = bool(sig.get("triggered"))
            state.setdefault("results", []).append({
                "symbol": sig["symbol"], "tf": sig["tf"], "pattern": sig.get("pattern"), "direction": sig["direction"],
                "entry_type": sig["entry_type"], "score": sig.get("score"), "rr": sig.get("rr"), "htf": sig.get("htf"),
                "conditional": bool(sig.get("conditional")), "filled": filled, "ambiguous": bool(sig.get("ambiguous")),
                "outcome": sig.get("outcome", "timeout"), "status": sig.get("status"),
                "r": round(sig.get("r", 0.0) - (fee_r if filled else 0.0), 3),
                "bars_to_tp1": round((sig["tp1_ms"] - sig["triggered_ms"]) / tf_ms) if sig.get("tp1_ms") and sig.get("triggered_ms") else None,
                "closed_at": int(time.time()),
            })
            state["results"] = state["results"][-800:]
            active.pop(sid, None)
            rec = state["sent"].get(sig["sent_key"])
            if isinstance(rec, dict) and abs(float(rec.get("ts", 0)) - sig["sent_ts"]) < 1:
                state["sent"].pop(sig["sent_key"], None)  # 訊號結束就解除冷卻
    save_state(state)


def perf_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """成績統計（R 為單筆初始風險）：成交率、勝率（到 TP1）、平均 R、期望值、獲利因子、最大回撤、最長連虧"""
    filled = [r for r in rows if r.get("filled", r.get("outcome") in ("win", "loss", "win_partial", "protect", "ai_exit"))]
    rs = [float(r.get("r", 1.0 if r["outcome"] == "win" else -1.0 if r["outcome"] == "loss" else 0.0)) for r in filled]
    wins = sum(r["outcome"] in ("win", "win_partial") for r in filled)
    gains, losses = sum(x for x in rs if x > 0), -sum(x for x in rs if x < 0)
    eq = peak = dd = 0.0
    streak = max_streak = 0
    for x in rs:
        eq += x
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
        streak = streak + 1 if x < 0 else 0
        max_streak = max(max_streak, streak)
    return {
        "n": len(rows), "filled": len(filled), "fill_rate": len(filled) / len(rows) if rows else 0,
        "win_rate": wins / len(filled) if filled else 0, "exp": sum(rs) / len(rs) if rs else 0,
        "pf": gains / losses if losses else float("inf") if gains else 0, "max_dd": dd, "max_streak": max_streak,
        "total": sum(rs),
        "cancel_rate": sum(r["outcome"] in ("cancel", "broken", "expired") for r in rows) / len(rows) if rows else 0,
    }


def _perf_line(name: str, rows: list[dict[str, Any]]) -> str:
    p_ = perf_summary(rows)
    if not p_["filled"]:
        return f"• {html.escape(name)}：{p_['n']} 筆，尚無成交（取消／失效 {p_['cancel_rate']:.0%}）"
    pf = "∞" if p_["pf"] == float("inf") else f"{p_['pf']:.2f}"
    return (f"• {html.escape(name)}：成交 {p_['filled']}/{p_['n']}，勝率 <b>{p_['win_rate']:.0%}</b>，"
            f"期望值 <b>{p_['exp']:+.2f}R</b>，獲利因子 {pf}，最大回撤 {p_['max_dd']:.1f}R，最長連虧 {p_['max_streak']}，"
            f"取消／失效 {p_['cancel_rate']:.0%}")


def build_stats_text(state: dict[str, Any]) -> str:
    """/stats：實際成績。確認進場的單是正式成績；條件掛單（＝直接掛 0.618）當對照組"""
    res = state.get("results", [])
    if not res:
        return "📊 <b>訊號成績</b>\n目前還沒有結束的訊號，累積一段時間後再查。"
    main = [r for r in res if not r.get("conditional")]
    base = [r for r in res if r.get("conditional")]
    lines = [_perf_line("確認進場（正式）", main)]
    if base:
        lines.append(_perf_line("條件掛單（沒確認就結束的）", base))
    for tf in dict.fromkeys(r["tf"] for r in main):
        lines.append(_perf_line(tf, [r for r in main if r["tf"] == tf]))
    for lo, hi, name in ((8, 10, "評分 8–10"), (6, 7.99, "評分 6–8"), (0, 5.99, "評分 6 以下")):
        rows = [r for r in main if r.get("score") is not None and lo <= float(r["score"]) <= hi]
        if rows:
            lines.append(_perf_line(name, rows))
    for sym in dict.fromkeys(r["symbol"] for r in main):
        lines.append(_perf_line(sym.split("/")[0], [r for r in main if r["symbol"] == sym]))
    be = ""
    p_ = perf_summary(main)
    rr = [float(r["rr"]) for r in main if r.get("rr")]
    if rr:
        b = sum(rr) / len(rr)
        be = f"\n平均計畫盈虧比 1:{b:.1f}，損益兩平勝率約 {1 / (1 + b):.0%}（目前 {p_['win_rate']:.0%}）"
    return ("📊 <b>訊號成績（最近 {} 筆）</b>\n".format(len(res)) + "\n".join(lines) + be
            + "\n<i>R＝單筆初始風險，已扣手續費。樣本少於 30 筆時參考價值有限。</i>")


# -------------------- 錯誤處理 --------------------
ERROR_ALERT_AFTER = int(os.getenv("ERROR_ALERT_AFTER", "2"))  # 同一組連續失敗幾次才發 Telegram 通知


def _record_failure(
    state: dict[str, Any], symbol: str, tf: str, exc: Exception, status_lines: list[str], error_lines: list[str]
) -> None:
    """
    出錯時：取消「已掃描」標記，下一輪會重掃同一根 K 棒；
    偶發的網路錯誤只記在紀錄裡，同一組連續失敗 ERROR_ALERT_AFTER 次才推 Telegram。
    """
    key = f"{symbol}|{tf}"
    raw = _redact(str(exc))
    if "Connection" in raw or "Timeout" in raw or "timed out" in raw:
        reason = "網路連線中斷（已自動重試）"
    else:
        reason = raw[:120]
    with _state_lock:
        state["scanned"].pop(key, None)
        fails = state.setdefault("fails", {})
        rec = fails.get(key) or {}
        count = rec.get("count", 0) + 1 if time.time() - rec.get("ts", 0) < 3 * 3600 else 1
        fails[key] = {"count": count, "ts": time.time()}
    err_msg = f"• <b>{html.escape(symbol.split('/')[0])} ({tf})</b>：❌ {html.escape(reason)}（連續 {count} 次）"
    status_lines.append(err_msg)
    if count >= ERROR_ALERT_AFTER:
        error_lines.append(err_msg)
    print(f"[錯誤 {count} 次] {symbol} {tf}: {raw}")


# -------------------- 主流程 --------------------
def log_event(
    state: dict[str, Any], symbol: str, tf: str, bar_ms: int | None, status: str, reason: str, sig_id: str = ""
) -> None:
    """逐筆事件紀錄（回放核對用）：商品、時區、K 棒時間、策略版本、狀態、原因、訊號編號"""
    bar_txt = datetime.fromtimestamp(bar_ms / 1000, TZ_TW).strftime("%Y-%m-%d %H:%M") if bar_ms else ""
    state.setdefault("events", []).append({
        "logged": datetime.now(TZ_TW).strftime("%Y-%m-%d %H:%M:%S"), "symbol": symbol, "tf": tf, "tz": "UTC+8",
        "bar": bar_txt, "ver": STRATEGY_VERSION, "status": status, "reason": re.sub(r"<[^>]+>", "", reason)[:200],
        "id": sig_id,
    })
    state["events"] = state["events"][-600:]


def _push_signal(
    state: dict[str, Any], out: list[str], symbol: str, tf: str, df: pd.DataFrame, *,
    direction: str, entry_type: str, entry_p: float, sl_p: float, tp_p: float, valid_bars: int,
    risk_score: int, risk_lvl: str, cond: str, summary: str, pattern_name: str, setup_line: str,
    trend_lines: Any = None, htf_trend: str = "range", fib: dict[str, Any] | None = None,
    setup_label: str = "型態", title_word: str = "AI 型態警報", extra_lines: str = "",
    tp2_p: float | None = None, projection: list[tuple[float, float, str]] | None = None, swing_id: str = "",
    stage: str = "entered", reply_to: int | None = None,
    score_label: str = "AI 評分", score_value: float | None = None,
    track_extra: dict[str, Any] | None = None, swing_extra: dict[str, Any] | None = None,
    marks: dict[str, Any] | None = None,
    title_override: str = "", summary_lines: str = "",
) -> list[str]:
    """畫標記圖 → 推 Telegram → 記錄冷卻與追蹤（型態版、斐波那契版共用）"""
    key = f"{symbol}|{tf}"
    bar_close_ms = int((df["dt"].iloc[-1] + timedelta(minutes=TF_MINUTES_MAP.get(tf, 30))).timestamp() * 1000)
    sig_id = f"{symbol}|{tf}|{bar_close_ms}|{STRATEGY_VERSION}|{stage}"
    with _state_lock:  # 同一個收盤事件只處理一次（避免重複送）
        if sig_id in state.setdefault("sig_ids", {}):
            out.append(f"• <b>{html.escape(symbol.split('/')[0])} ({tf})</b>：這根收盤的訊號已處理過，不重複推")
            print(f"[重複] {sig_id} 已處理過")
            return out
    short_sym = html.escape(symbol.split("/")[0])
    pat_name = html.escape(pattern_name)
    last_price = float(df["close"].iloc[-1])
    rr = abs(tp_p - entry_p) / abs(entry_p - sl_p)
    lev, sl_dist_pct, margin_loss_pct = _suggest_leverage(entry_p, sl_p)
    tf_mins = TF_MINUTES_MAP.get(tf, 30)
    close_dt = (df["dt"].iloc[-1] + timedelta(minutes=tf_mins)).to_pydatetime().astimezone(TZ_TW)
    expire_dt = close_dt + timedelta(minutes=tf_mins * valid_bars)
    cond_safe = html.escape(cond[:120])
    summary_safe = html.escape(summary[:300])
    dir_label = "🟢 做多 LONG" if direction == "long" else "🔴 做空 SHORT"
    is_high = risk_score >= HIGH_SCORE

    with _state_lock:  # 訊號編號（例 ZEC31）：同一波段的觀察和確認共用一個編號，方便回報
        code = (swing_extra or {}).get("code") or ""
        if not code:
            state["sig_seq"] = state.get("sig_seq", 0) + 1
            code = f"{symbol.split('/')[0].upper()}{state['sig_seq']}"
    if title_override:
        title_override = title_override.replace("</b>\n", f"｜{code}</b>\n", 1)
    short_id = f"{STRATEGY_VERSION}·{datetime.fromtimestamp(bar_close_ms / 1000, TZ_TW):%m%d-%H%M}·{stage}"
    if marks is not None:  # 圖和文字用同一份訊號資料：圖上也印同一個 ID
        marks = {**marks, "bar_info": (marks.get("bar_info", "") + f" · ID {short_id}").strip(" ·")}
    with _render_lock:  # matplotlib 不是 thread-safe，畫圖時排隊
        marked_chart = render_chart_png(
            df, symbol, tf, entry=entry_p, stop_loss=sl_p, take_profit=tp_p,
            trend_lines=trend_lines, high_score=risk_score if is_high else None, fib=fib,
            take_profit2=tp2_p, projection=projection, marks=marks,
        )
    title = (
        f"🔥 <b>【AI 高分精選 {risk_score}/10】{html.escape(symbol)} ({tf})</b>\n"
        if is_high else f"🔔 <b>{title_word}｜{html.escape(symbol)} ({tf})</b>\n"
    )
    caption = (
        title
        + f"• <b>方向</b>：{dir_label}\n"
        + f"• <b>{setup_label}</b>：{setup_line}\n"
        + f"• <b>大週期 {HTF_MAP.get(tf, '')}</b>：{HTF_TEXT.get(htf_trend, '')}\n"
        + f"• <b>{score_label}</b>：{score_value if score_value is not None else risk_score}/10"
        + (f"（{html.escape(risk_lvl)}）" if risk_lvl else "") + "\n"
        + f"• <b>現價</b>：{_fmt_price(last_price)}（已收盤 K 棒 {close_dt:%m-%d %H:%M}，{html.escape(str(df.attrs.get('source', EXCHANGE_ID)))}）\n"
        + f"• <b>進場方式</b>：{entry_type}"
        + (f"｜{cond_safe}" if cond_safe else "") + "\n"
        + f"• <b>{'觀察價' if entry_type == '條件掛單' else '入場'}</b> <code>{_fmt_price(entry_p)}</code> ｜ <b>止損</b> <code>{_fmt_price(sl_p)}</code> ｜ "
        + (f"<b>止盈1</b> <code>{_fmt_price(tp_p)}</code>（R:R 1:{rr:.1f}）｜ <b>止盈2</b> <code>{_fmt_price(tp2_p)}</code>\n"
           if tp2_p else f"<b>止盈</b> <code>{_fmt_price(tp_p)}</code>（R:R 1:{rr:.1f}）\n")
        + extra_lines
        + f"• <b>有效至</b>：{expire_dt:%m-%d %H:%M}（{valid_bars} 根 {tf} K 線內，過了就作廢）\n"
        + (f"• <b>止損距離</b>：{sl_dist_pct:.2f}%" if marks is not None
           else f"• <b>建議倍率上限</b>：<code>{lev}x</code>（止損距離 {sl_dist_pct:.2f}%）")
    )
    analysis = f"• <b>AI 分析</b>：{summary_safe}\n<i>以上為 AI 判讀，不是投資建議，請自行控管風險。</i>"
    if summary_lines:  # 短版在上；其餘收進可展開區塊（同一則訊息，點開才看）
        drop = ("• <b>進場方式", "• <b>觀察價</b>", "• <b>入場</b>", "• <b>現價", "• <b>有效至")
        body = "\n".join(ln for ln in caption.split("\n")[1:] if not ln.startswith(drop))
        caption = (title_override + summary_lines + "<blockquote expandable>\n📄 <b>詳細資料（點開）</b>\n" + body
                   + f"\n• <b>訊號 ID</b>：{short_id}（圖上同一個 ID）")
        analysis = analysis + "\n</blockquote>"
    with _send_lock:
        msg_id = send_telegram_photo(marked_chart, caption, analysis, reply_to=reply_to)

    now_ts = time.time()
    with _state_lock:
        state["sig_ids"][sig_id] = now_ts
        state["sig_ids"] = {k: v for k, v in state["sig_ids"].items() if now_ts - v < 14 * 86400}
        log_event(state, symbol, tf, bar_close_ms, "觀察價" if entry_type == "條件掛單" else entry_type,
                  f"{pattern_name} {direction} 入場 {_fmt_price(entry_p)} 止損 {_fmt_price(sl_p)} 止盈 {_fmt_price(tp_p)}", sig_id)
        state["sent"][key] = {"pattern": pattern_name, "direction": direction, "entry": entry_p, "ts": now_ts}
        if swing_id:  # 同一波段：條件掛單推一次、確認進場再推一次
            state.setdefault("fib_swings", {})[key] = {"id": swing_id, "stage": stage, "msg_id": msg_id, **(swing_extra or {}),
                                                       "code": code}
        reg = state.setdefault("signals", {}).setdefault(code, {
            "code": code, "symbol": symbol, "tf": tf, "direction": direction, "created": now_ts, "msg_ids": []})
        reg.update(watch=entry_p if entry_type == "條件掛單" else reg.get("watch"), estimate=entry_p, sl=sl_p, tp1=tp_p,
                   tp2=tp2_p, lev=lev, sig_id=sig_id)
        if msg_id:
            reg["msg_ids"].append(msg_id)
        state["signals"] = {c: v for c, v in state["signals"].items()
                            if now_ts - v["created"] < 30 * 86400 or state.get("journal", {}).get(c, {}).get("status") == "OPEN"}
        if stage == "entered":  # 確認進場後，舊的條件掛單就不用再追蹤
            for sid in [k for k, v in state["active"].items() if v.get("sent_key") == key and v.get("conditional")]:
                state["active"].pop(sid, None)
        # 反向訊號提醒：同一個幣還有追蹤中的相反方向訊號
        for old in state["active"].values():
            if old["symbol"] == symbol and old["direction"] != direction:
                warn = (
                    f"🔄 <b>出現反向訊號｜{html.escape(symbol)}</b>\n"
                    f"{tf} 剛出現「{pat_name}」{'做多' if direction == 'long' else '做空'}訊號，"
                    f"和這筆 {old['tf']} {'做多' if old['direction'] == 'long' else '做空'}計畫方向相反，請留意。"
                )
                with _send_lock:
                    send_telegram_text(warn, reply_to=old.get("msg_id"))
        state["active"][f"{key}|{int(now_ts)}"] = {
            "symbol": symbol, "tf": tf, "pattern": pattern_name, "direction": direction,
            "entry_type": entry_type, "entry": entry_p, "stop_loss": sl_p, "take_profit": tp_p, "lev": lev,
            "signal_close_ms": int((df["dt"].iloc[-1] + timedelta(minutes=tf_mins)).timestamp() * 1000),
            "expire_ms": int(expire_dt.timestamp() * 1000),
            "triggered": entry_type == "市價進場", "msg_id": msg_id, "sent_key": key, "sent_ts": now_ts,
            **({"triggered_ms": int((df["dt"].iloc[-1] + timedelta(minutes=tf_mins)).timestamp() * 1000)}
               if entry_type == "市價進場" else {}),
            "score": score_value if score_value is not None else risk_score, "rr": round(rr, 2), "htf": htf_trend,
            "take_profit2": tp2_p,
            "conditional": entry_type == "條件掛單",  # 條件掛單不算進勝率統計
            "status": "ACTIVE" if entry_type == "市價進場" else "WAITING", "sig_id": sig_id, "code": code,
            **(track_extra or {}),
        }
        save_state(state)
    badge = f"🔥✅ 已發圖（{risk_score}/10）" if is_high else f"✅ 已發圖（{pat_name}，{risk_score}/10）"
    out.append(f"• <b>{short_sym} ({tf})</b>：{badge}")
    print(f"[已推播] {symbol} {tf}: {direction} {pattern_name} 評分 {risk_score}/10, 建議 {lev}x")
    return out


def analyze_combo(
    state: dict[str, Any], symbol: str, tf: str, df: pd.DataFrame, raw_chart: bytes, htf_trend: str = "range"
) -> list[str]:
    """單一幣種 + 週期：AI 兩關 → 驗證 → 推播。會在多執行緒中同時跑"""
    out: list[str] = []
    short_sym = html.escape(symbol.split("/")[0])
    key = f"{symbol}|{tf}"
    s1 = stage1_detect_pattern_from_chart(symbol, tf, df, raw_chart)
    if not _to_bool(s1.get("has_pattern")):
        out.append(f"• <b>{short_sym} ({tf})</b>：無明確型態")
        print(f"[第一關過濾] {symbol} {tf} 無明確型態")
        return out

    pat_name = html.escape(str(s1.get("pattern_name") or "未命名型態"))
    bias_raw = str(s1.get("bias") or "待突破確認")
    print(f"[第一關命中] {symbol} {tf}: {pat_name} ({bias_raw})")

    s2 = stage2_score_risk_and_plan(symbol, tf, df, raw_chart, s1, htf_trend)
    risk_score = max(0, min(10, _to_int(s2.get("risk_score"), 0)))
    if risk_score < MIN_AI_CONFIDENCE:
        out.append(
            f"• <b>{short_sym} ({tf})</b>：🟡 有「{pat_name}」但評分 {risk_score}/10（未達 {MIN_AI_CONFIDENCE}）"
        )
        print(f"[第二關過濾] {symbol} {tf} {pat_name} 評分 {risk_score}/10")
        return out

    # ---- 方向：以第二關為準，沒給才看第一關；都不明確就不推 ----
    dir_raw = str(s2.get("direction") or "")
    if "多" in dir_raw or "long" in dir_raw.lower():
        direction = "long"
    elif "空" in dir_raw or "short" in dir_raw.lower():
        direction = "short"
    elif "偏多" in bias_raw:
        direction = "long"
    elif "偏空" in bias_raw:
        direction = "short"
    else:
        out.append(f"• <b>{short_sym} ({tf})</b>：⚠️ AI 沒給出明確多空方向，不推播")
        return out

    # ---- 大週期趨勢過濾 ----
    against = (direction == "long" and htf_trend == "down") or (direction == "short" and htf_trend == "up")
    not_aligned = (direction == "long" and htf_trend != "up") or (direction == "short" and htf_trend != "down")
    if (HTF_FILTER == "against" and against) or (HTF_FILTER == "align" and not_aligned):
        out.append(f"• <b>{short_sym} ({tf})</b>：🚫 逆大週期趨勢（{HTF_MAP.get(tf)} {HTF_TEXT[htf_trend]}），不推播")
        print(f"[大週期過濾] {symbol} {tf} {direction} vs {htf_trend}")
        return out

    last_price = float(df["close"].iloc[-1])
    atr = float(df["atr"].iloc[-1])
    entry_type = str(s2.get("entry_type") or "")
    if "突破" in entry_type:
        entry_type = "突破掛單"
    elif "回踩" in entry_type or "限價" in entry_type:
        entry_type = "回踩限價"
    else:
        entry_type = "市價進場"

    entry_p = last_price if entry_type == "市價進場" else _to_float(s2.get("entry"))
    sl_p = _to_float(s2.get("stop_loss"))
    tp_p = _to_float(s2.get("take_profit"))
    if entry_p is None or sl_p is None or tp_p is None:
        out.append(f"• <b>{short_sym} ({tf})</b>：⚠️ AI 點位缺漏，不推播")
        return out

    ok, reason = _validate_trade_plan(direction, entry_p, sl_p, tp_p, last_price, atr)
    if ok and entry_type == "突破掛單":
        if (direction == "long" and entry_p <= last_price) or (direction == "short" and entry_p >= last_price):
            entry_type = "市價進場"  # 價格已經過了突破點，視同現在進場
            entry_p = last_price
            ok, reason = _validate_trade_plan(direction, entry_p, sl_p, tp_p, last_price, atr)
    if ok and entry_type == "市價進場":
        # 追高殺低：RSI 已經很極端還要市價追
        rsi = _to_float(df["rsi"].iloc[-1]) or 50
        if (direction == "long" and rsi >= RSI_CHASE) or (direction == "short" and rsi <= 100 - RSI_CHASE):
            ok, reason = False, f"RSI {rsi:.0f} 過於極端，市價進場等於追高殺低"
        # 突破型態沒放量：假突破機率高
        breakout_words = ("突破", "跌破", "三角", "楔形", "旗", "通道", "Sweep", "獵取")
        vol, vol_ma = float(df["volume"].iloc[-1]), _to_float(df["vol_ma20"].iloc[-1]) or 0
        if ok and VOL_CONFIRM > 0 and vol_ma > 0 and any(w_ in str(s1.get("pattern_name")) for w_ in breakout_words):
            if vol < VOL_CONFIRM * vol_ma:
                ok, reason = False, f"突破量能不足（{vol / vol_ma:.1f} 倍均量 < {VOL_CONFIRM}）"
    if not ok:
        out.append(f"• <b>{short_sym} ({tf})</b>：⚠️ 點位校驗未通過（{html.escape(reason)}）")
        print(f"[點位校驗過濾] {symbol} {tf}: {reason}")
        return out

    return _push_signal(
        state, out, symbol, tf, df,
        direction=direction, entry_type=entry_type, entry_p=entry_p, sl_p=sl_p, tp_p=tp_p,
        valid_bars=max(1, min(6, _to_int(s2.get("valid_bars"), 3))), risk_score=risk_score,
        risk_lvl=str(s2.get("risk_level") or ""), cond=str(s2.get("entry_condition") or ""),
        summary=str(s2.get("summary") or ""), pattern_name=str(s1.get("pattern_name") or "未命名型態"),
        setup_line=f"{pat_name}（{html.escape(bias_raw)}）", trend_lines=s1.get("trend_lines"), htf_trend=htf_trend,
    )


# ==================== 斐波那契策略 ====================
def find_fib_setup(df: pd.DataFrame) -> dict[str, Any] | None:
    """
    在圖上的範圍（最近 PLOT_BARS 根）找最大的一段波段：
      - 低點在前、高點在後 = 上漲波段 → 等回撤做多
      - 高點在前、低點在後 = 下跌波段 → 等反彈做空
    回傳波段資訊；不成立回傳 None 並印出原因。
    """
    seg = df.tail(PLOT_BARS).reset_index(drop=True)
    n = len(seg)
    atr = float(seg["atr"].iloc[-1])
    # 同價位時取最後出現的那根（波段起點貼近真正開始發動的位置）
    hi_i, lo_i = int(seg["high"][::-1].idxmax()), int(seg["low"][::-1].idxmin())
    hi, lo = float(seg["high"].iloc[hi_i]), float(seg["low"].iloc[lo_i])
    up = lo_i < hi_i
    a_bar, b_bar = (lo_i, hi_i) if up else (hi_i, lo_i)   # a = 波段起點(1.0)，b = 波段終點(0)
    a, b = (lo, hi) if up else (hi, lo)
    leg = abs(b - a)
    bars_after = n - 1 - b_bar
    if atr <= 0 or leg < FIB_MIN_LEG_ATR * atr:
        return {"skip": f"波段太小（{leg / atr if atr else 0:.1f} 倍 ATR < {FIB_MIN_LEG_ATR}）"}
    if b_bar - a_bar < 5:
        return {"skip": "波段 K 線數太少"}
    if bars_after < 2:
        return {"skip": "波段還在延伸，尚未開始回撤"}
    if bars_after > FIB_MAX_BARS_AFTER:
        return {"skip": f"波段高低點已過 {bars_after} 根 K 線，太舊"}
    lv = {r: _round_px(b - r * (b - a)) for r in FIB_LEVELS}
    depth = lambda px: (b - px) / (b - a)  # 0=波段終點，1=波段起點
    closes_after = seg["close"].iloc[b_bar + 1:]
    inv_px = _round_px(b - FIB_INVALID_LEVEL * (b - a))
    beyond = (closes_after <= inv_px) if up else (closes_after >= inv_px)  # 收盤剛好等於失效價也算失效
    if bool(beyond.any()):
        side = "反彈收盤突破" if not up else "回撤收盤跌破"
        return {"skip": f"{side} {FIB_INVALID_LEVEL:g}，原本的{'做多' if up else '做空'}構想失效"}
    return {
        "direction": "long" if up else "short", "a": a, "b": b, "a_bar": a_bar, "b_bar": b_bar,
        "levels": lv, "depth": depth, "atr": atr, "bars_after": bars_after, "seg": seg,
    }


def swing_pivots(H: Any, L: Any, k: int = PIVOT_K) -> tuple[list[int], list[int]]:
    """轉折高低點：中間那根的高點要「嚴格高於」左右各 k 根（低點相反）；右側 k 根都收盤後才成立"""
    highs, lows = [], []
    for i in range(k, len(H) - k):
        nb = [j for j in range(i - k, i + k + 1) if j != i]
        if all(H[i] > H[j] for j in nb):
            highs.append(i)
        if all(L[i] < L[j] for j in nb):
            lows.append(i)
    return highs, lows


def structure_marks(setup: dict[str, Any]) -> dict[str, Any]:
    """
    上破、下破用同一套標準（收盤判定，收盤剛好等於界線不算突破）：
      bos   ＝主波段收盤突破前一個結構點 (起點, 突破K, 價位)
      sweep ＝只有影線穿越、收盤收回（記為觸價，不算突破）
      local ＝主波段結束後的局部反向突破（做空時＝局部向上突破，代表短線轉強）
      hl    ＝回落低點抬高（做空時）/反彈高點降低（做多時）
    """
    seg = setup["seg"]
    long_ = setup["direction"] == "long"
    a_bar, b_bar = setup["a_bar"], setup["b_bar"]
    H, L, C = (seg[x].to_numpy(float) for x in ("high", "low", "close"))
    n = len(seg)
    highs, lows = swing_pivots(H, L)
    out: dict[str, Any] = {"bos": None, "sweep": None, "local": None, "hl": None}
    piv = [i for i in (highs if long_ else lows) if i < a_bar]
    if piv:
        src = max(piv, key=lambda i: H[i]) if long_ else min(piv, key=lambda i: L[i])
        lvl = float(H[src] if long_ else L[src])
        rng = range(a_bar + 1, b_bar + 1)
        k = next((i for i in rng if (C[i] > lvl if long_ else C[i] < lvl)), None)
        if k is not None:
            out["bos"] = (src, k, lvl)
        else:
            w_ = next((i for i in rng if (H[i] > lvl if long_ else L[i] < lvl)), None)
            if w_ is not None:
                out["sweep"] = (src, w_, lvl)
    # 主波段結束後的局部反向結構
    opp = [i for i in (lows if long_ else highs) if i > b_bar]
    for p in reversed(opp):
        lvl = float(L[p] if long_ else H[p])
        k = next((i for i in range(p + 1, n) if (C[i] < lvl if long_ else C[i] > lvl)), None)
        if k is not None:
            out["local"] = (p, k, lvl)
            break
    same = [i for i in (highs if long_ else lows) if i > b_bar]
    if same:
        ext = float(H[b_bar] if long_ else L[b_bar])
        j = same[-1]
        if (H[j] < ext) if long_ else (L[j] > ext):
            out["hl"] = (j, float(H[j] if long_ else L[j]))
    return out


def structure_text(st: dict[str, Any], long_: bool) -> str:
    parts = []
    word = "突破" if long_ else "跌破"
    if st.get("bos"):
        parts.append(f"主波段收盤{word} {_fmt_price(st['bos'][2])} ✅")
    elif st.get("sweep"):
        parts.append(f"{_fmt_price(st['sweep'][2])} 只被影線穿過、收盤收回（未確認{word}）")
    if st.get("hl"):
        parts.append(f"{'反彈高點降低' if long_ else '回落低點抬高'}（{_fmt_price(st['hl'][1])}）")
    if st.get("local"):
        parts.append(f"局部{'向下跌破' if long_ else '向上突破'} {_fmt_price(st['local'][2])}（收盤確認）"
                     f"＝短線轉{'弱' if long_ else '強'}，主波段尚未反轉")
    return "；".join(parts)


def vol_ratio(seg: pd.DataFrame) -> float | None:
    """本根成交量 ÷ 前 20 根已收盤均量"""
    base = _to_float(seg["vol_ma20"].iloc[-1])
    return float(seg["volume"].iloc[-1]) / base if base else None


def check_reversal(seg: pd.DataFrame, long_: bool, a_bar: int, b_bar: int) -> list[str]:
    """
    到點位後的反轉確認（任一成立就算一個）：
      長影線、吞噬、回撤量縮＋反轉量增、小結構轉向（CHoCH 簡化版：收盤跌破／站上前 3 根的低／高點）
    """
    out: list[str] = []
    last, prev = seg.iloc[-1], seg.iloc[-2]
    o, h, l, c, v = (float(last[x]) for x in ("open", "high", "low", "close", "volume"))
    po, pc = float(prev["open"]), float(prev["close"])
    rng = max(h - l, 1e-12)
    if long_:
        if (min(o, c) - l) / rng >= 0.5 and c >= o:
            out.append("長下影線")
        if c > o and pc < po and c >= po and o <= pc:
            out.append("多頭吞噬")
    else:
        if (h - max(o, c)) / rng >= 0.5 and c <= o:
            out.append("長上影線")
        if c < o and pc > po and c <= po and o >= pc:
            out.append("空頭吞噬")
    impulse_vol = float(seg["volume"].iloc[a_bar:b_bar + 1].mean())
    pull_vol = float(seg["volume"].iloc[b_bar + 1:-1].mean()) if len(seg) - 1 > b_bar + 1 else impulse_vol
    vol_ma = _to_float(seg["vol_ma20"].iloc[-1]) or 0
    turned = (c > o) if long_ else (c < o)
    if pull_vol < 0.8 * impulse_vol and turned and vol_ma and v > vol_ma:
        out.append(f"{'回撤' if long_ else '反彈'}量縮、{'上漲' if long_ else '下跌'}量增")
    prev3 = seg.iloc[-4:-1]
    if long_ and c > float(prev3["high"].max()):
        out.append("小結構轉多")
    if not long_ and c < float(prev3["low"].min()):
        out.append("小結構轉空")
    return out


def _between(x: float, a: float, b: float) -> bool:
    """a 是否落在 x 與 b 之間：代表這段回撤/反彈曾經碰到點位 a"""
    return min(x, b) <= a <= max(x, b)


def plan_fib_trade(
    setup: dict[str, Any], df: pd.DataFrame, ltf_check: Any = None, next_open: float | None = None
) -> dict[str, Any] | None:
    """
    進場：
      - 剛好在 0.618／0.786（或 0.382／0.5 且和均線重疊）＋出現反轉確認 → 現價進場
      - 到點位但還沒確認 → 不推，等下一根
      - 還沒到點位 → 推「條件掛單」：到價且出現確認才進（之後確認了會再推一次）
    止損：優先放在實際結構高/低點（這段回撤/反彈的極端價）外側 FIB_SL_ATR 倍 ATR。
    """
    seg, depth, atr = setup["seg"], setup["depth"], setup["atr"]
    long_ = setup["direction"] == "long"
    a_, b_ = setup["a"], setup["b"]
    leg = b_ - a_
    at = lambda r: _round_px(b_ - r * leg)
    last_close = float(seg["close"].iloc[-1])
    d_now = depth(last_close)
    pull = seg.iloc[setup["b_bar"] + 1:]
    struct = float(pull["low"].min()) if long_ else float(pull["high"].max())  # 回撤/反彈的實際極端價
    ema20, ema50 = float(seg["ema20"].iloc[-1]), float(seg["ema50"].iloc[-1])
    tol = FIB_AT_LEVEL_ATR * atr

    def ema_confluence(price: float) -> bool:
        return min(abs(price - ema20), abs(price - ema50)) <= tol * 2

    recent = seg.tail(3)
    if FIB_CONFIRM_MODE == "next":
        # ZEC 報告：A 未到價 → B 候選（當根最高價碰到點位、收盤收回點位這一側）→ C 下一根收盤跌破（做多：站上）候選 K 低（高）點才確認
        cand, last = seg.iloc[-2], seg.iloc[-1]
        hit = (lambda bar, lv: float(bar["low"]) <= lv) if long_ else (lambda bar, lv: float(bar["high"]) >= lv)
        back = (lambda bar, lv: float(bar["close"]) > lv) if long_ else (lambda bar, lv: float(bar["close"]) < lv)
        ext_w, brk_w = ("高", "站上") if long_ else ("低", "跌破")
        at_level, confirms, status, reached = None, [], "", ""
        for r in (0.786, 0.618, 0.5, 0.382):
            lv_ = at(r)
            if r in (0.5, 0.382) and not ema_confluence(lv_):
                continue  # 淺回撤只有在和均線壓力/支撐重疊時才算
            c_ext = float(cand["high"] if long_ else cand["low"])
            if hit(cand, lv_) and back(cand, lv_):
                follow = (last_close > c_ext) if long_ else (last_close < c_ext)
                if follow:
                    at_level = r
                    confirms = [f"候選K觸價 {_fmt_price(lv_)} 後收回", f"下一根收盤{brk_w}候選K{ext_w}點 {_fmt_price(c_ext)}"]
                    confirms += [c for c in check_reversal(seg, long_, setup["a_bar"], setup["b_bar"]) if c not in confirms]
                    break
                if not (hit(last, lv_) and back(last, lv_)):
                    status = status or (f"{r:g}（{_fmt_price(lv_)}）候選過期：下一根收盤沒有{brk_w}候選K{ext_w}點 "
                                        f"{_fmt_price(c_ext)}，回到觀察")
            if hit(last, lv_) and back(last, lv_):
                l_ext = float(last["high"] if long_ else last["low"])
                status = (f"{r:g}（{_fmt_price(lv_)}）出現候選K（觸價後收回），等下一根收盤{brk_w} {_fmt_price(l_ext)} 才確認")
                break
            if hit(last, lv_) and r in (0.618, 0.786) and not reached:
                # 到價但收盤沒有收回：不是候選；觀察位改看下一個更深的點位（0.786），由下面的觀察價流程處理
                reached = f"已到 {r:g}（{_fmt_price(lv_)}）但收盤沒有收回，尚未確認、沒有候選"
        if at_level is None and status:
            return {"skip": status, "status": status}
        if at_level is not None and ltf_check is not None and ltf_check():
            confirms.append(f"小週期 CHoCH 轉{'多' if long_ else '空'}")
        need = 0
    else:
        reached = ""
        # 「在點位上」：收盤離點位夠近，或最近 3 根的影線碰到點位後收回
        recent = seg.tail(3)
        touch = float(recent["low"].min()) if long_ else float(recent["high"].max())
        at_level = None
        for r in (0.786, 0.618, 0.5, 0.382):
            # 觸價（影線碰到）或收盤貼近點位，而且收盤必須回到點位「這一側」（剛好等於不算收回）
            back = (last_close > at(r)) if long_ else (last_close < at(r))
            near = abs(last_close - at(r)) <= tol or _between(touch, at(r), last_close)
            if not (back and near):
                continue
            if r in (0.5, 0.382) and not ema_confluence(at(r)):
                continue  # 淺回撤只有在和均線壓力/支撐重疊時才算
            at_level = r
            break
        confirms = check_reversal(seg, long_, setup["a_bar"], setup["b_bar"]) if at_level is not None else []
        if at_level is not None and ltf_check is not None and ltf_check():
            confirms.append(f"小週期 CHoCH 轉{'多' if long_ else '空'}")
        need = FIB_CONFIRM_MIN + (1 if at_level in (0.5, 0.382) else 0)

    if at_level is not None and len(confirms) >= need and ENTRY_STYLE == "limit":
        return {"skip": f"限價模式：{at_level:g} 已確認反轉，但只在回撤價掛限價、不追確認後進場"}
    if at_level is not None and len(confirms) >= need:
        # 確認是在收盤才成立 → 最早只能用「下一根開盤價」成交，不能回填點位價
        if next_open is not None and ((next_open <= at(at_level)) if long_ else (next_open >= at(at_level))):
            return {"skip": f"已收盤確認，但下一根開盤 {_fmt_price(next_open)} 回到 {at_level:g}（{_fmt_price(at(at_level))}）另一側，取消模擬進場"}
        entry_type, entry_r = "市價進場", at_level
        entry = next_open if next_open is not None else last_close
        sl_base = float(recent["low"].min()) if long_ else float(recent["high"].max())  # 這次碰點位的結構高/低點
        sl_src = f"這次碰點位的結構{'低' if long_ else '高'}點 {_fmt_price(sl_base)}"
    elif at_level is not None:
        return {"skip": f"已到 {at_level:g} 點位，但還沒出現反轉確認（{len(confirms)}/{need}），等下一根"}
    elif d_now < 0.236:
        return {"skip": f"目前回撤只有 {d_now:.2f}，離 0.618 太遠，先不掛"}
    elif d_now < 0.618:
        entry_type, entry_r = ("回踩限價" if ENTRY_STYLE == "limit" else "條件掛單"), 0.618
        entry, sl_base = at(0.618), at(0.786)
        sl_src = f"0.786（{_fmt_price(sl_base)}）"
    elif d_now < 0.786:
        entry_type, entry_r = ("回踩限價" if ENTRY_STYLE == "limit" else "條件掛單"), 0.786
        entry, sl_base = at(0.786), at(0.886)
        sl_src = f"0.886（{_fmt_price(sl_base)}）"
    else:
        return {"skip": f"目前回撤 {d_now:.2f} 已經太深"}

    # 止損：結構點外側 + ATR 緩衝，且至少 MIN_SL_ATR 倍 ATR
    buf = FIB_SL_ATR * atr
    sl = (min(sl_base, entry) - buf) if long_ else (max(sl_base, entry) + buf)
    sl_struct = sl
    sl = min(sl, entry - MIN_SL_ATR * atr) if long_ else max(sl, entry + MIN_SL_ATR * atr)
    sl_basis = f"{sl_src}{'減' if long_ else '加'} {FIB_SL_ATR:g} × ATR(14) {_fmt_price(atr)} ＝ {_fmt_price(buf)}"
    sl_short = f"{sl_src} {'−' if long_ else '+'} {FIB_SL_ATR:g}×ATR {_fmt_price(buf)}"
    if abs(sl - sl_struct) > 1e-12:
        sl_basis += f"，再放寬到最少 {MIN_SL_ATR:g} ATR"
    tp1, tp2 = at(0.0), at(-0.272)
    step = 10 ** -(1 if abs(sl) >= 1000 else 2 if abs(sl) >= 10 else 3 if abs(sl) >= 1 else 5)
    sl = (np.floor(sl / step) * step) if long_ else (np.ceil(sl / step - 1e-9) * step)  # 取整時往外（更安全的一邊）
    sl = _round_px(float(sl))
    rr_target = tp1
    if entry_type == "回踩限價":  # 回測：0.7R 先平一半、剩餘保本放到前高/前低，勝率較高
        near = _round_px(entry + (1 if long_ else -1) * TP1_R * abs(entry - sl))
        if (near < tp1) if long_ else (near > tp1):
            tp1, tp2 = near, tp1
        rr_target = tp2
    if entry_type == "市價進場" and ((entry >= tp1) if long_ else (entry <= tp1)):
        return {"skip": f"試算入場 {_fmt_price(entry)} 已經到第一目標 {_fmt_price(tp1)}，略過這次進場"}

    speed = max(abs(leg) / max(setup["b_bar"] - setup["a_bar"], 1), 0.3 * atr)
    bars_to_entry = 0 if entry_type == "市價進場" else max(1, round(abs(last_close - entry) / (speed * 0.6)))
    bars_to_tp1 = max(2, round(abs(tp1 - entry) / speed))
    bars_to_tp2 = max(2, round(abs(tp2 - tp1) / speed))
    side = "多" if long_ else "空"
    if entry_type == "市價進場":
        cond = (f"收盤 {_fmt_price(last_close)} 在 {entry_r:g}（{_fmt_price(at(entry_r))}）收回且出現：{'、'.join(confirms)}，"
                + (f"以下一根開盤 {_fmt_price(entry)} 估算成交，做{side}" if next_open is not None
                   else f"以收盤價 {_fmt_price(entry)} 估算成交（拿不到下一根開盤），做{side}"))
    elif entry_type == "回踩限價":
        cond = f"在 {_fmt_price(entry)}（{entry_r:g}）掛限價做{side}，碰到就成交；成交前收盤越過 {FIB_INVALID_LEVEL:g} 取消"
    else:
        cond = f"觀察價 {_fmt_price(entry)}（{entry_r:g}），還不是進場價；收盤確認才會再推一次"
    invalid_px = at(FIB_INVALID_LEVEL)
    scenarios = (
        f"若{'回撤' if long_ else '反彈'}不到 {_fmt_price(at(entry_r))} 就{'上漲' if long_ else '回落'}："
        f"可能直接{'回測前高' if long_ else '回測前低'} {_fmt_price(tp1)}，不追\n"
        f"  若收盤{'跌破' if long_ else '突破'} {FIB_INVALID_LEVEL:g}（{_fmt_price(invalid_px)}）：{'做多' if long_ else '做空'}構想失效"
    )
    return {
        "entry": entry, "stop_loss": sl, "take_profit": tp1, "take_profit2": tp2, "rr_target": rr_target, "sl_short": sl_short,
        "entry_type": entry_type,
        "valid_bars": 2 if entry_type == "市價進場" else max(FIB_PENDING_BARS, bars_to_entry + 2),
        "entry_r": entry_r, "cond": cond, "confirms": confirms, "scenarios": scenarios,
        "name": f"斐波那契 {entry_r:g} " + ("確認進場" if entry_type == "市價進場" else "觀察價"),
        "depth_now": d_now, "ext1272": tp2, "ext1618": at(-0.618), "struct": struct,
        "bars": (bars_to_entry, bars_to_tp1, bars_to_tp2), "sl_basis": sl_basis, "reached": reached,
    }


def fib_ai_review(
    symbol: str, tf: str, df: pd.DataFrame, chart: bytes, setup: dict[str, Any], plan: dict[str, Any], htf_trend: str
) -> dict[str, Any]:
    """讓 AI 看畫好斐波那契的圖，只負責打分與說明，不改點位"""
    recent = df.tail(20)[["dt", "open", "high", "low", "close", "volume", "rsi"]].copy()
    recent["dt"] = recent["dt"].dt.tz_convert(TZ_TW).dt.strftime("%m-%d %H:%M")
    dir_txt = "做多" if setup["direction"] == "long" else "做空"
    prompt = f"""你是嚴格的加密貨幣交易風控官，專精斐波那契回撤交易。圖上是 {symbol} ({timeframe_label(tf)}) 的 K 線，
紫色虛線是程式找出的波段（{_fmt_price(setup['a'])} → {_fmt_price(setup['b'])}），橫線為斐波那契回撤位，黃色區為 0.5–0.618。
程式的計畫：{dir_txt}，{plan['entry_type']}，入場 {_fmt_price(plan['entry'])}，止損 {_fmt_price(plan['stop_loss'])}，止盈 {_fmt_price(plan['take_profit'])}。
條件：{plan['cond']}。已出現的反轉確認：{'、'.join(plan.get('confirms') or []) or '無（條件掛單）'}。大週期（{HTF_MAP.get(tf, tf)}）趨勢：{HTF_TEXT.get(htf_trend, '不明確')}。
最近 20 根 K 線（UTC+8）：
{recent.round(5).to_string(index=False)}

請評估這筆斐波那契計畫：
- 波段是否乾淨、明確（不是盤整中隨便抓的高低點）
- 回撤是否有序（不是一根大 K 直接砸穿）、回撤區是否和前高前低、均線等支撐壓力重疊
- 是否順大週期趨勢、量能與 RSI 是否配合
- 是否有市場結構（CHoCH）、訂單塊（OB）或公允價值缺口（FVG）支持這個進場位置
- 止損是否放在實際結構高/低點外側，而不是只靠比例
risk_score 1～10 整數（代表信心，不是勝率）；任何一項明顯不合格請給 5 以下。

只回傳純 JSON：
{{"risk_score": 整數, "risk_level": "低風險" 或 "中風險" 或 "高風險", "summary": "用 2 句繁體中文說明理由與操作重點",
  "counter_risk": "一句話：這筆單最可能失敗的原因（反向風險）"}}"""
    return _call_gemini([
        {"text": prompt},
        {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(chart).decode("utf-8")}},
    ])


def timeframe_label(tf: str) -> str:
    return f"{tf} 週期"


# ==================== 規則評分 / OB・FVG / 小週期確認 / 倉位 ====================
SCORE_WEIGHTS = {"大週期趨勢": 20, "市場結構": 20, "斐波那契位置": 15, "OB/FVG 共振": 15, "成交量": 10, "盈虧比": 10, "波動率": 10}


def find_ob_fvg(seg: pd.DataFrame, setup: dict[str, Any], price: float, tol: float) -> list[dict[str, Any]]:
    """
    在主波段內找 FVG（公允價值缺口）與 OB（訂單塊），回傳 [{kind, lo, hi, bar, contains, dist, filled}]
    共振定義（第二版報告 01）：
      contains＝進場價落在區內；dist＝進場價離區域邊緣的距離（在區內為 0）
      filled＝這個區域在本次回撤/反彈之前就已被完全回補（FVG）或收盤穿越（OB）→ 視為失效，不計分
    """
    long_ = setup["direction"] == "long"
    a_bar, b_bar = setup["a_bar"], setup["b_bar"]
    atr = setup["atr"]
    H, L, O, C = (seg[x].to_numpy(float) for x in ("high", "low", "open", "close"))
    n = len(seg)
    check_end = max(b_bar + 1, n - 3)  # 最近 3 根是正在測試的區域，不算「之前已回補」
    zones: list[dict[str, Any]] = []

    def add(kind: str, lo: float, hi: float, bar: int, filled: bool) -> None:
        contains = lo < price < hi  # 只碰到邊界＝相鄰，不算在區內（避免相鄰區間重複計分）
        dist = 0.0 if contains else min(abs(price - lo), abs(price - hi))
        zones.append({"kind": kind, "lo": lo, "hi": hi, "bar": bar, "contains": contains, "dist": dist, "filled": filled})

    fvg = None
    for i in range(max(a_bar + 1, 1), min(b_bar, n - 1)):
        if long_ and H[i - 1] < L[i + 1]:
            lo, hi = H[i - 1], L[i + 1]
        elif not long_ and L[i - 1] > H[i + 1]:
            lo, hi = H[i + 1], L[i - 1]
        else:
            continue
        after = slice(i + 2, check_end)
        filled = bool((L[after] <= lo).any()) if long_ else bool((H[after] >= hi).any())
        cand = {"lo": lo, "hi": hi, "bar": i - 1, "filled": filled}
        d = 0 if lo <= price <= hi else min(abs(price - lo), abs(price - hi))
        if fvg is None or d < fvg[0]:
            fvg = (d, cand)
    if fvg and fvg[0] <= tol:
        add("FVG", **fvg[1])
    ob = None
    for j in range(max(a_bar - 3, 0), min(b_bar, n - 1)):
        strong = abs(C[j + 1] - O[j + 1]) >= 1.2 * atr
        if not strong or not ((long_ and C[j] < O[j] and C[j + 1] > O[j + 1]) or
                              (not long_ and C[j] > O[j] and C[j + 1] < O[j + 1])):
            continue
        lo, hi = L[j], H[j]
        after = slice(j + 2, check_end)
        filled = bool((C[after] < lo).any()) if long_ else bool((C[after] > hi).any())
        d = 0 if lo <= price <= hi else min(abs(price - lo), abs(price - hi))
        if ob is None or d < ob[0]:
            ob = (d, {"lo": lo, "hi": hi, "bar": j, "filled": filled})
    if ob and ob[0] <= tol:
        add("OB", **ob[1])
    return zones


def ob_fvg_score(zones: list[dict[str, Any]], fib_zone: tuple[float, float] | None = None) -> tuple[int, list[str]]:
    """15＝進場價同時在 OB 與 FVG 內；10＝在一個區內、另一個在容許距離內；8＝只在一個區內；4＝只是接近；已回補的不算"""
    live = [z for z in zones if not z["filled"]]
    inside = [z for z in live if z["contains"]]
    near = [z for z in live if not z["contains"]]
    if len(inside) >= 2:
        pts = 15
    elif inside and near:
        pts = 10
    elif inside:
        pts = 8
    elif near:
        pts = 4
    else:
        pts = 0
    labels = []
    for z in zones:
        st = ("已回補，不計" if z["filled"] else "進場價在區內" if z["contains"]
              else "進場價剛好在邊界（相鄰，不算區內）" if z["dist"] == 0 else f"進場價在區外 {_fmt_price(z['dist'])}")
        ov = ""
        if fib_zone:  # 用未四捨五入的價位算和 0.5–0.618 回撤區的交集寬度
            w_ = min(z["hi"], max(fib_zone)) - max(z["lo"], min(fib_zone))
            ov = f"；和 0.5–0.618 區重疊 {_fmt_price(w_)}" if w_ > 0 else "；和 0.5–0.618 區沒有重疊"
        labels.append(f"{z['kind']} {_fmt_price(z['lo'])}–{_fmt_price(z['hi'])}（中點 {_fmt_price((z['lo'] + z['hi']) / 2)}；{st}{ov}）")
    return pts, labels


def ltf_choch(symbol: str, tf: str, long_: bool) -> bool:
    """小週期 CHoCH：小週期最近的擺動低（做空）/高（做多）被收盤突破＝結構轉向"""
    ltf = LTF_MAP.get(tf)
    if not ltf:
        return False
    try:
        ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})  # 每個執行緒自己開，避免共用
        d = _ohlcv_to_df(ex.fetch_ohlcv(symbol, timeframe=ltf, limit=60), ltf)
    except Exception as exc:
        print(f"[小週期] {symbol} {ltf} 取得失敗: {_redact(str(exc))[:80]}")
        return False
    if len(d) < 15:
        return False
    H, L, C = d["high"].to_numpy(float), d["low"].to_numpy(float), float(d["close"].iloc[-1])
    ext = int(np.argmax(H[-40:]) if not long_ else np.argmin(L[-40:])) + len(d) - min(40, len(d))
    highs, lows = swing_pivots(H, L)  # 和主圖同一套轉折定義（左右各 PIVOT_K 根，嚴格高/低於）
    cand = [i for i in (highs if long_ else lows) if i > ext]
    piv = (H[cand[-1]] if long_ else L[cand[-1]]) if cand else None
    if piv is None:
        return False
    return C < piv if not long_ else C > piv


def score_fib(
    setup: dict[str, Any], plan: dict[str, Any], seg: pd.DataFrame, htf: str, htf2: str | None
) -> tuple[float, list[tuple[str, int, int]], list[str]]:
    """透明的規則評分（0–10），回傳 (分數, 明細[(項目, 得分, 滿分)], OB/FVG 標籤)"""
    long_ = setup["direction"] == "long"
    want = "up" if long_ else "down"
    pts: dict[str, int] = {}
    t1 = 1 if htf == want else 0.5 if htf == "range" else 0
    t2 = (1 if htf2 == want else 0.5 if htf2 in ("range", None) else 0)
    pts["大週期趨勢"] = round(20 * (0.6 * t1 + 0.4 * t2))
    conf = plan.get("confirms") or []
    pts["市場結構"] = 20 if any("CHoCH" in c for c in conf) else 12 if any("小結構" in c for c in conf) else 8 if conf else 0
    pts["斐波那契位置"] = {0.618: 15, 0.786: 12, 0.5: 10, 0.382: 6}.get(plan["entry_r"], 5)
    zones = find_ob_fvg(seg, setup, plan["entry"], FIB_AT_LEVEL_ATR * setup["atr"])
    lv_ = setup.get("levels") or {}
    pts["OB/FVG 共振"], obf = ob_fvg_score(zones, (lv_[0.5], lv_[0.618]) if 0.5 in lv_ and 0.618 in lv_ else None)
    plan["zones"] = zones
    impulse_vol = float(seg["volume"].iloc[setup["a_bar"]:setup["b_bar"] + 1].mean())
    pull_vol = float(seg["volume"].iloc[setup["b_bar"] + 1:].mean())
    vol_last, vol_ma = float(seg["volume"].iloc[-1]), _to_float(seg["vol_ma20"].iloc[-1]) or 0
    pts["成交量"] = (5 if pull_vol < 0.8 * impulse_vol else 0) + (5 if vol_ma and vol_last > vol_ma else 0)
    rr = abs(plan["take_profit"] - plan["entry"]) / (abs(plan["entry"] - plan["stop_loss"]) or 1e-12)
    pts["盈虧比"] = 10 if rr >= 3 else 7 if rr >= 2 else 4 if rr >= 1.5 else 0
    atr_series = seg["atr"].dropna()
    ratio = float(atr_series.iloc[-1] / atr_series.median()) if len(atr_series) else 1
    pts["波動率"] = 10 if 0.7 <= ratio <= 1.5 else 0 if ratio > 2.5 else 5
    detail = [(k, pts[k], SCORE_WEIGHTS[k]) for k in SCORE_WEIGHTS]
    return round(sum(pts.values()) / 10, 1), detail, obf


def be_price(entry: float, long_: bool) -> float:
    """保本價（第二版報告 06）：涵蓋進出場雙邊手續費與滑價"""
    cost = (2 * FEE_PCT + SLIPPAGE_PCT) / 100 * entry
    return entry + cost if long_ else entry - cost


def position_lines(
    symbol: str, entry: float, sl: float, tp1: float, tp2: float | None, lev: int, long_: bool
) -> str:
    """
    倉位（第二版報告 05）：下單數量 = 帳戶資金 × 單筆風險 ÷（止損價差 + 雙邊手續費 + 滑價）
    依交易所數量精度、最小下單量、合約面額調整；附保證金、強平粗估、資金費率
    """
    sl_pct = abs(entry - sl) / entry
    margin_loss = sl_pct * lev * 100
    lev_txt = (f"• <b>槓桿</b>：上限 <code>{lev}x</code>；若用 {lev}x 逐倉，打損約虧<b>這筆保證金</b>的 {margin_loss:.0f}%"
               f"（止損價差 {sl_pct * 100:.2f}% × {lev}，不是帳戶的 {margin_loss:.0f}%）\n")
    if ACCOUNT_BALANCE <= 0:
        return lev_txt + "• <b>倉位</b>：未計算（沒有設定帳戶資金與風險比例），只發觀察提醒；可自行用「可承受虧損 ÷ 止損價差」估算\n"
    risk_usd = ACCOUNT_BALANCE * RISK_PCT / 100
    unit_risk = abs(entry - sl) + (2 * FEE_PCT + SLIPPAGE_PCT) / 100 * entry
    qty = risk_usd / unit_risk
    mk = _MARKETS.get(symbol) or {}
    csize = float(mk.get("contractSize") or 1)
    contracts = qty / csize
    note = ""
    if _PRECISION_EX is not None and mk:
        try:
            contracts = float(_PRECISION_EX.amount_to_precision(symbol, contracts))
        except Exception:
            pass
        min_amt = mk.get("min_amount")
        if min_amt and contracts < float(min_amt):
            note += f"\n  ⚠️ 低於交易所最小下單量 {min_amt}，這筆風險設定下單不了"
    qty = contracts * csize
    notional = qty * entry
    margin = notional / max(lev, 1)
    part = TP1_CLOSE_PCT if tp2 else 1.0
    tp1_profit = qty * part * abs(tp1 - entry) - qty * entry * 2 * FEE_PCT / 100 * part
    if sl_pct >= 1 / max(lev, 1) - MMR:
        note += "\n  ⚠️ 止損在估計強平價之後，請降低槓桿"
    if margin > ACCOUNT_BALANCE:
        note += "\n  ⚠️ 需要的保證金超過帳戶資金"
    fr = _FUNDING.get(symbol)
    fr_txt = ""
    if fr is not None:
        pay = (fr > 0) == long_
        fr_txt = f"，資金費率 {fr * 100:+.4f}%（{'持倉要付' if pay else '持倉可收'}）"
    qty_txt = f"{contracts:g} 張（{qty:.4f} 顆）" if csize != 1 else f"{qty:.4f}"
    return lev_txt + (
        f"• <b>倉位</b>（帳戶 {ACCOUNT_BALANCE:,.0f}U、風險 {RISK_PCT:g}%）：數量 <code>{qty_txt}</code>，"
        f"名目 {notional:,.0f}U，保證金 {margin:,.0f}U（{lev}x），打損約 -{qty * unit_risk:,.1f}U（含費用滑價），"
        f"TP1 約 +{tp1_profit:,.1f}U{fr_txt}{note}\n"
        "  <i>保證金模式、標記價格觸發與實際強平價請以交易所為準</i>\n"
    )


def history_bars_hint(state: dict[str, Any], tf: str) -> str:
    """有足夠歷史樣本時，用區間呈現到 TP1 大約要幾根；沒有就不給時間"""
    xs = sorted(r["bars_to_tp1"] for r in state.get("results", [])
                if r.get("tf") == tf and r.get("bars_to_tp1") is not None)
    if len(xs) < 10:
        return ""
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
    return f"• <b>歷史參考</b>：過去 {len(xs)} 筆 {tf} 訊號，成交後到 TP1 約 {q(0.25)}–{q(0.75)} 根（中位數 {q(0.5)}）\n"



def analyze_fib(
    state: dict[str, Any], symbol: str, tf: str, df: pd.DataFrame, _raw_chart: bytes | None, htf_trend: str = "range"
) -> list[str]:
    """斐波那契版：程式找波段與點位 → 過濾 → AI 看圖打分 → 推播"""
    out: list[str] = []
    short_sym = html.escape(symbol.split("/")[0])
    tag = f"• <b>{short_sym} ({tf})</b>："

    setup = find_fib_setup(df)
    if not setup or "skip" in setup:
        reason = (setup or {}).get("skip", "找不到波段")
        out.append(tag + f"無斐波那契機會（{html.escape(reason)}）")
        print(f"[斐波那契] {symbol} {tf} 略過：{reason}")
        return out
    direction = setup["direction"]
    swing_id = f"{setup['a']:.8g}>{setup['b']:.8g}"
    prev = state.get("fib_swings", {}).get(f"{symbol}|{tf}")
    if isinstance(prev, str):
        prev = {"id": prev, "stage": "entered"}
    same_swing = isinstance(prev, dict) and prev.get("id") == swing_id
    if same_swing and prev.get("stage") == "entered":
        out.append(tag + "同一個波段已經推播過，不重複推")
        print(f"[斐波那契] {symbol} {tf} 同一波段 {swing_id} 已推過")
        return out

    against = (direction == "long" and htf_trend == "down") or (direction == "short" and htf_trend == "up")
    not_aligned = (direction == "long" and htf_trend != "up") or (direction == "short" and htf_trend != "down")
    if (HTF_FILTER == "against" and against) or (HTF_FILTER == "align" and not_aligned):
        out.append(tag + f"🚫 逆大週期趨勢（{HTF_MAP.get(tf)} {HTF_TEXT[htf_trend]}），不推播")
        print(f"[大週期過濾] {symbol} {tf} {direction} vs {htf_trend}")
        return out

    plan = plan_fib_trade(
        setup, df, ltf_check=(lambda: ltf_choch(symbol, tf, direction == "long")) if LTF_CONFIRM else None,
        next_open=df.attrs.get("next_open"),
    )
    # 已有同向持倉：交給持倉規則管理，不再推新的進場（也不會因此平掉既有部位）
    held = [v for v in state.get("active", {}).values()
            if v.get("symbol") == symbol and v.get("tf") == tf and v.get("triggered") and not v.get("done")
            and (ONE_AT_A_TIME or v.get("direction") == direction)]
    if held and plan and "skip" not in plan:
        out.append(tag + "已有持倉，交給持倉與停損規則處理，不重複進場")
        print(f"[斐波那契] {symbol} {tf} 已有持倉，略過新訊號")
        return out
    if (plan and "skip" not in plan and same_swing and plan["entry_type"] == "市價進場" and prev.get("expire_ms")
            and int(time.time() * 1000) >= prev["expire_ms"]):
        exp_txt = datetime.fromtimestamp(prev["expire_ms"] / 1000, TZ_TW).strftime("%m-%d %H:%M")
        out.append(tag + f"整組訊號已到期（有效至 {exp_txt}），不再新進場")
        return out
    if plan and "skip" not in plan and same_swing and plan["entry_type"] != "市價進場":
        out.append(tag + "條件掛單已推過，等到價確認")
        return out
    if not plan or "skip" in plan:
        reason = (plan or {}).get("skip", "")
        out.append(tag + f"有波段但{html.escape(reason)}")
        print(f"[斐波那契] {symbol} {tf} {direction} 波段成立，但{reason}")
        return out

    last_price = float(df["close"].iloc[-1])
    atr = setup["atr"]
    ok, reason = _validate_trade_plan(
        direction, plan["entry"], plan["stop_loss"], plan.get("rr_target", plan["take_profit"]), last_price, atr,
        max_entry_atr=99,  # 掛單價本來就會離現價有段距離，用有效時間控管
    )
    if not ok:
        out.append(tag + f"⚠️ 點位校驗未通過（{html.escape(reason)}）")
        print(f"[點位校驗過濾] {symbol} {tf}: {reason}")
        return out

    # ---- 透明規則評分 ----
    htf2 = _HTF2.get(f"{symbol}|{tf}")
    rule_score, detail, obf = score_fib(setup, plan, setup["seg"], htf_trend, htf2)
    is_entry = plan["entry_type"] == "市價進場"
    is_limit = plan["entry_type"] == "回踩限價"
    # ---- 交易資格（報告 03）：必要條件獨立於總分 ----
    rr_now = abs(plan.get("rr_target", plan["take_profit"]) - plan["entry"]) / abs(plan["entry"] - plan["stop_loss"])
    must = {
        "大週期不逆勢": not ((direction == "long" and htf_trend == "down") or (direction == "short" and htf_trend == "up")),
        "市場結構已確認": bool(plan.get("confirms")) and is_entry,
        f"盈虧比 ≥ {MIN_RR}": rr_now >= MIN_RR,
    }
    if is_limit:  # 限價模式不等反轉確認（回測：等確認反而較差）
        must.pop("市場結構已確認")
    missing = [k for k, v in must.items() if not v]
    if (is_entry or is_limit) and missing:
        out.append(tag + f"⚠️ 必要條件未成立（{'、'.join(missing)}），只觀察")
        return out
    if is_entry and rule_score < MIN_RULE_SCORE:
        out.append(tag + f"🟡 {html.escape(plan['name'])} 但規則評分 {rule_score}/10（未達 {MIN_RULE_SCORE}）")
        print(f"[規則評分過濾] {symbol} {tf} {rule_score}")
        return out

    fib_draw = {"levels": setup["levels"], "a_bar": setup["a_bar"], "b_bar": setup["b_bar"]}
    b1, b2, b3 = plan["bars"]
    projection = [
        (b1, plan["entry"], "Entry" if is_entry else "Limit" if plan["entry_type"] == "回踩限價" else "Watch"),
        (b1 + b2, plan["take_profit"], "TP1"),
        (b1 + b2 + b3, plan["take_profit2"], "TP2"),
    ]
    projection = [pt for pt in projection if pt[0] > 0]  # 示意路徑（不代表時間）
    ai_score, risk_lvl, summary, counter = None, "", "程式依斐波那契規則產生（未經 AI 複審）。", ""
    if FIB_USE_AI:
        with _render_lock:
            review_chart = render_chart_png(
                df, symbol, tf, entry=plan["entry"], stop_loss=plan["stop_loss"], take_profit=plan["take_profit"],
                fib=fib_draw, dpi=CHART_DPI_AI, take_profit2=plan["take_profit2"], projection=projection,
            )
        rv = fib_ai_review(symbol, tf, df, review_chart, setup, plan, htf_trend)
        ai_score = max(0, min(10, _to_int(rv.get("risk_score"), 0)))
        risk_lvl, summary = str(rv.get("risk_level") or ""), str(rv.get("summary") or "")
        counter = str(rv.get("counter_risk") or "")
        if ai_score < MIN_AI_CONFIDENCE:
            out.append(tag + f"🟡 {html.escape(plan['name'])} 但 AI 評分 {ai_score}/10（未達 {MIN_AI_CONFIDENCE}）")
            print(f"[AI 複審過濾] {symbol} {tf} {plan['name']} 評分 {ai_score}/10")
            return out

    lv = setup["levels"]
    long_ = direction == "long"
    detail_txt = "、".join(f"{k} {g}/{m}" for k, g, m in detail)
    lev = _suggest_leverage(plan["entry"], plan["stop_loss"])[0]
    move = "回撤" if long_ else "反彈"
    be = be_price(plan["entry"], long_)
    invalid_px = lv.get(FIB_INVALID_LEVEL)
    risk_px = abs(plan["entry"] - plan["stop_loss"])
    sgn = 1 if long_ else -1
    prot_parts = []
    for trig, lock_r in PROTECT_STEPS:
        trig_px = plan["entry"] + sgn * trig * risk_px
        if (trig_px >= plan["take_profit"]) if long_ else (trig_px <= plan["take_profit"]):
            continue  # 比 TP1 還遠的步驟交給 TP1 後的保本規則
        lock_txt = f"保本 <code>{_fmt_price(be)}</code>" if lock_r <= 0 else f"鎖 +{lock_r:g}R <code>{_fmt_price(plan['entry'] + sgn * lock_r * risk_px)}</code>"
        prot_parts.append(f"到 +{trig:g}R（{_fmt_price(trig_px)}）→ 止損移到{lock_txt}")
    prot_line = (f"• <b>回吐保護</b>：{'；'.join(prot_parts)}；回到保護價就套保出場，會通知你"
                 + ("（以實際成交價為準）" if not is_entry else "") + "\n") if prot_parts else ""
    if REVIEW_ON:
        trig_px, trig_lab = _review_trigger({"entry": plan["entry"], "stop_loss": plan["stop_loss"], "direction": direction,
                                             "fib": {f"{r:g}": px for r, px in lv.items()}})
        prot_line += (f"• <b>持倉檢查</b>：成交後走到 {trig_lab} 再回吐一半以上，AI 會判斷續抱／套保／出場；"
                      f"有反轉或虧損風險才通知你\n")
    tp_mgmt = (
        f"• <b>出場管理</b>：TP1 確認成交後平 {TP1_CLOSE_PCT:.0%}，剩餘止損移到保本 <code>{_fmt_price(be)}</code>"
        f"（入場 {'+' if long_ else '−'} 每單位成本 {_fmt_price(abs(be - plan['entry']))}；回覆 /fill 成交價後自動重算），TP2 平剩餘\n"
        if 0 < TP1_CLOSE_PCT < 1 else ""
    )
    elig = (
        "• <b>交易資格</b>：✅ 必要條件全部成立\n" if not missing
        else f"• <b>交易資格</b>：⏳ 觀察中，尚未成立：{'、'.join(missing)}（<b>不可先掛單成交</b>）\n"
    )
    cmp_ = "≤" if long_ else "≥"
    if is_limit:
        ep = _fmt_price(plan["entry"])
        stop_def = (
            f"• <b>限價規則</b>：盤中碰到 {ep} 程式就當作成交（模擬；實際以交易所回報為準，觸價不一定全部成交）；"
            f"沒回到 {ep} 就先到 {_fmt_price(plan['take_profit2'])} 或到期＝撤單（不算止損）；"
            f"成交後 {tf} 收盤 {cmp_} {_fmt_price(invalid_px)}（{FIB_INVALID_LEVEL:g}，含等於）以收盤出場（成交那根不算、TP1 之後不適用），"
            f"盤中先碰硬止損 {_fmt_price(plan['stop_loss'])} 就先算止損\n"
        )
    elif not is_entry:  # 觀察價：觸價、收盤確認、成交、取消分開寫
        ep = _fmt_price(plan["entry"])
        cancel_txt = (f"觸價後 {tf} 收盤 {cmp_} {ep} 取消（剛好等於也取消）" if invalid_px is not None and abs(invalid_px - plan["entry"]) < 1e-9
                      else f"{tf} 收盤 {cmp_} {_fmt_price(invalid_px)}（{FIB_INVALID_LEVEL:g}）取消")
        seg_ = setup["seg"]
        far = float(seg_["low"].iloc[setup["b_bar"] + 1:].min()) if long_ else float(seg_["high"].iloc[setup["b_bar"] + 1:].max())
        side_w, brk_w, ext_w = ("上方", "站上", "高") if long_ else ("下方", "跌破", "低")
        confirm_txt = (f"當根收盤收回 {ep} {side_w}＝候選；下一根收盤{brk_w}候選K{ext_w}點＝訊號確認（沒有就候選過期、回到觀察）"
                       if FIB_CONFIRM_MODE == "next" else f"{tf} 收盤收回 {ep} {side_w}＋反轉確認＝訊號")
        stop_def = (
            f"• <b>目前狀態</b>：{html.escape(plan.get('reached') or '未到價')}（這段{'回撤最低' if long_ else '反彈最高'} {_fmt_price(far)}）\n"
            f"• <b>觀察價規則</b>：盤中碰到 {ep}＝到價（不成交）；{confirm_txt}；"
            f"成交用確認後下一根開盤價估算，開盤 {cmp_} {ep} 取消；未成交時 {cancel_txt}，不記成止損；取消不影響已有持倉\n"
        )
    else:
        stop_def = (
            f"• <b>失效 vs 止損</b>：{tf} 收盤{'跌破' if long_ else '突破'} <code>{_fmt_price(invalid_px)}</code>（含等於）＝以收盤出場；"
            f"<code>{_fmt_price(plan['stop_loss'])}</code>＝硬止損\n"
            if invalid_px is not None else ""
        )
    stop_def += f"• <b>止損依據</b>：{plan['sl_basis']}；成交後以最新成交價盤中觸及就算（不用等收盤）；倉位依這個距離計算\n"
    st_marks = structure_marks(setup)
    st_txt = structure_text(st_marks, long_)
    vr = vol_ratio(setup["seg"])
    struct_line = (f"• <b>結構</b>（收盤判定）：{st_txt}" if st_txt else "") + (
        f"{'；' if st_txt else '• <b>量比</b>：'}本根量 ÷ 前 20 根均量 {vr:.2f}" if vr else "")
    struct_line = struct_line + "\n" if struct_line else ""
    risk_ = abs(plan["entry"] - plan["stop_loss"]) or 1e-12
    r1_, r2_ = abs(plan["take_profit"] - plan["entry"]) / risk_, abs(plan["take_profit2"] - plan["entry"]) / risk_
    be_r_ = abs(be - plan["entry"]) / risk_
    cost_r = (2 * FEE_PCT + SLIPPAGE_PCT) / 100 * plan["entry"] / risk_
    g_all, g_be = TP1_CLOSE_PCT * r1_ + (1 - TP1_CLOSE_PCT) * r2_, TP1_CLOSE_PCT * r1_ + (1 - TP1_CLOSE_PCT) * be_r_
    rr_line = (
        f"• <b>報酬試算</b>（{'以觀察價假設、' if not is_entry else '以試算入場、'}各平 {TP1_CLOSE_PCT:.0%}）：全到 TP2 毛 +{g_all:.2f}R／扣費約 +{g_all - cost_r:.2f}R；"
        f"只到 TP1、剩餘保本 毛 +{g_be:.2f}R／扣費約 +{g_be - cost_r:.2f}R；止損 -1R（兩個目標不能相加）\n"
        if 0 < TP1_CLOSE_PCT < 1 else ""
    )
    recalc = ""
    if is_entry and same_swing and prev.get("plan_entry"):
        recalc = (
            f"• <b>確認後重算</b>：原計畫入場 <code>{_fmt_price(prev['plan_entry'])}</code>（R:R 1:{prev.get('plan_rr', 0):.2f}）"
            f" → 現在 <code>{_fmt_price(plan['entry'])}</code>（R:R 1:{rr_now:.2f}），止損、倉位、評分都已重算\n"
        )
    scen = (
        f"• <b>情境</b>：\n"
        f"  ① {move}到 {_fmt_price(plan['entry'])} 後{'轉強' if long_ else '轉弱'} → "
        + ("已確認，照計畫執行\n" if is_entry else "限價成交，照計畫管理\n" if is_limit else "進入確認流程，確認了才進\n")
        + f"  ② 沒{move}就{'突破前高' if long_ else '跌破前低'} {_fmt_price(plan['take_profit2'] if is_limit else plan['take_profit'])} → 取消原計畫、重新分析\n"
        f"  ③ 收盤{'跌破' if long_ else '突破'} {FIB_INVALID_LEVEL:g}（{_fmt_price(lv[FIB_INVALID_LEVEL]) if FIB_INVALID_LEVEL in lv else ''}）→ "
        f"這筆策略失效（不一定代表 {HTF_MAP.get(tf, '大週期')} 趨勢反轉）\n"
    )
    extra = (
        f"• <b>關鍵位</b>：0.5 <code>{_fmt_price(lv[0.5])}</code> ｜ 0.618 <code>{_fmt_price(lv[0.618])}</code> ｜ "
        f"0.786 <code>{_fmt_price(lv[0.786])}</code>\n"
        + (f"• <b>反轉確認</b>：{'、'.join(plan['confirms'])}\n" if plan["confirms"] else "")
        + (f"• <b>OB/FVG</b>：{'、'.join(obf)}\n" if obf else "")
        + struct_line + elig + recalc + stop_def + rr_line
        + f"• <b>規則評分明細</b>：{detail_txt}" + ("（條件掛單：結構分要等確認後才有）" if not is_entry and not is_limit else "") + "\n"
        + (f"• <b>AI 評分</b>：{ai_score}/10（{html.escape(risk_lvl)}）\n" if ai_score is not None else "")
        + (f"• <b>反向風險</b>：{html.escape(counter[:150])}\n" if counter else "")
        + prot_line + tp_mgmt
        + position_lines(symbol, plan["entry"], plan["stop_loss"], plan["take_profit"], plan["take_profit2"], lev, long_)
        + scen
        + history_bars_hint(state, tf)
    )
    leg_txt = f"{'上漲' if long_ else '下跌'}波段 {_fmt_price(setup['a'])} → {_fmt_price(setup['b'])}"
    # ---- 首則訊息的短版摘要（狀態、下一步、期限）；細節放進可展開的區塊 ----
    tf_min_ = TF_MINUTES_MAP.get(tf, 30)
    bar_dt = (df["dt"].iloc[-1] + timedelta(minutes=tf_min_)).to_pydatetime().astimezone(TZ_TW)
    expire_dt = bar_dt + timedelta(minutes=tf_min_ * plan["valid_bars"])
    live = df.attrs.get("live")
    coin = symbol.split("/")[0]
    pair = symbol.split(":")[0]
    ep, slp = _fmt_price(plan["entry"]), _fmt_price(plan["stop_loss"])
    tp1p, tp2p = _fmt_price(plan["take_profit"]), _fmt_price(plan["take_profit2"])
    px_line = (f"{bar_dt:%m/%d %H:%M} {tf} 收盤 {_fmt_price(last_price)}"
               + (f"｜即時約 {_fmt_price(live)}" if live else ""))
    side_w, brk_w, ext_w = ("上方", "站上", "高") if long_ else ("下方", "跌破", "低")
    if is_limit:
        head_title = f"📌 <b>{html.escape(pair)} · {tf}｜{'做多' if long_ else '做空'}限價掛單</b>\n"
        w_both = TP1_CLOSE_PCT * r1_ + (1 - TP1_CLOSE_PCT) * r2_
        w_be = TP1_CLOSE_PCT * r1_ + (1 - TP1_CLOSE_PCT) * be_r_
        summ = (f"{px_line}\n"
                f"待成交限價 <code>{ep}</code>（{plan['entry_r']:g}）｜止損 <code>{slp}</code>（{html.escape(plan.get('sl_short', ''))}）\n"
                f"TP1 <code>{tp1p}</code> 平 {TP1_CLOSE_PCT:.0%}、剩餘止損移到進場價｜TP2 <code>{tp2p}</code>\n"
                f"整筆（未扣費）：兩個目標都到 +{w_both:.2f}R｜到 TP1 後剩餘保本 +{w_be:.2f}R｜止損 -1R\n"
                f"<b>還沒成交</b>：沒回到限價就先到 {tp2p}，或到期 → 撤單（部分成交只撤剩下的）\n"
                f"<b>已成交</b>：盤中碰到 {slp} 先止損；{tf} 收盤 {cmp_} {_fmt_price(invalid_px)}（剛好等於也算）→ 以收盤出場"
                f"（成交那根不算，到 TP1 後改用保本）\n"
                f"有效至 {expire_dt:%m/%d %H:%M}（UTC+8）｜成交了請直接回覆這則：<code>/fill 均價 數量</code>\n")
    elif not is_entry:
        head_title = f"🔔 <b>{html.escape(pair)} · {tf}｜{'偏多' if long_ else '偏空'}觀察中，{'已到價、尚未確認' if plan.get('reached') else '尚未到價'}</b>\n"
        rule_txt = (f"觸價後，當根須收在 {ep} {side_w}。下一根收盤{brk_w}候選K{ext_w}點才確認。"
                    if FIB_CONFIRM_MODE == "next" else f"觸價後收回 {ep} {side_w}並出現反轉訊號才確認。")
        summ = (f"{px_line}｜觀察價 <code>{ep}</code>\n"
                f"止損 <code>{slp}</code>｜TP1 <code>{tp1p}</code>｜TP2 <code>{tp2p}</code>\n"
                f"{rule_txt}\n"
                f"未成交前若 {tf} 收盤 {cmp_} {_fmt_price(invalid_px)}，取消本次觀察（不算止損）。\n"
                f"有效至 {expire_dt:%m/%d %H:%M}（UTC+8）｜尚無成交價，報酬只以觀察價假設\n")
    else:
        head_title = f"🔔 <b>{html.escape(pair)} · {tf}｜{'做多' if long_ else '做空'}訊號確認（試算入場）</b>\n"
        summ = (f"{px_line}\n"
                f"試算入場 <code>{ep}</code>（下一根開盤價，不是你的成交價）\n"
                f"止損 <code>{slp}</code>｜TP1 <code>{tp1p}</code>（{r1_:.2f}R）｜TP2 <code>{tp2p}</code>\n"
                f"已進場請直接回覆這則：<code>/fill 均價 數量</code>，我會用實際價重算保本與報酬\n"
                f"有效至 {expire_dt:%m/%d %H:%M}（UTC+8），過了不再新進場\n")
    return _push_signal(
        state, out, symbol, tf, df,
        direction=direction, entry_type=plan["entry_type"], entry_p=plan["entry"], sl_p=plan["stop_loss"],
        tp_p=plan["take_profit"], valid_bars=plan["valid_bars"], risk_score=round(rule_score), risk_lvl="",
        cond=plan["cond"], summary=summary, pattern_name=plan["name"],
        setup_line=f"{html.escape(leg_txt)}（目前回撤 {plan['depth_now']:.2f}）",
        htf_trend=htf_trend, fib=fib_draw, setup_label="斐波那契", title_word="斐波那契訊號", extra_lines=extra,
        tp2_p=plan["take_profit2"], projection=projection, swing_id=swing_id,
        stage="entered" if is_entry else "limit",
        reply_to=(prev or {}).get("msg_id") if same_swing else None,
        score_label="規則評分（僅參考，不影響限價資格；回測中分數高低和勝率無關）" if is_limit else "規則評分", score_value=rule_score,
        track_extra={"invalid_px": invalid_px, "be_px": be, "cancel_px": plan["take_profit2"] if is_limit else None, "fib": {f"{r:g}": px for r, px in lv.items()},
                     "a_ms": int(setup["seg"]["timestamp"].iloc[setup["a_bar"]]),
                     "b_ms": int(setup["seg"]["timestamp"].iloc[setup["b_bar"]])},
        swing_extra=({"plan_entry": plan["entry"], "plan_rr": round(rr_now, 2), "expire_ms": int(expire_dt.timestamp() * 1000)}
                     if not is_entry else {"code": (prev or {}).get("code", "")} if same_swing else None),
        title_override=head_title, summary_lines=summ,
        marks={**_chart_marks(setup, plan, invalid_px, is_entry), "structure": st_marks, "vol_ratio": vr,
               "b_bar": setup["b_bar"], "tf": tf,
               "bar_info": f"last bar closed {(df['dt'].iloc[-1] + timedelta(minutes=TF_MINUTES_MAP.get(tf, 30))).tz_convert(TZ_TW):%m-%d %H:%M}"
                           f" · {df.attrs.get('source', EXCHANGE_ID)}",
               "info": _chart_info(tf, plan, invalid_px, is_entry, long_)},
    )


def _chart_info(tf: str, plan: dict[str, Any], invalid_px: float | None, is_entry: bool, long_: bool) -> str:
    """圖片標題列右側的規則摘要（英文，runner 沒有中文字型）"""
    cmp_ = "<=" if long_ else ">="
    sl = _fmt_price(plan["stop_loss"])
    if is_entry:
        return f"Entry {_fmt_price(plan['entry'])} (next open) | Exit: {tf} close {cmp_} {_fmt_price(invalid_px)} | SL {sl}"
    if plan.get("entry_type") == "回踩限價":
        return (f"Limit {_fmt_price(plan['entry'])} | Unfilled: cancel if TP2 first / expiry"
                f" | Filled: exit on {tf} close {cmp_} {_fmt_price(invalid_px)}, SL {sl} first")
    return (f"Watch {_fmt_price(plan['entry'])} ({'touched 0.618, no candidate' if plan.get('reached') else 'not reached'}) | Cancel if unfilled: {tf} close {cmp_} {_fmt_price(invalid_px)}"
            f" | SL after fill {sl}")


def _chart_marks(setup: dict[str, Any], plan: dict[str, Any], invalid_px: float | None, is_entry: bool) -> dict[str, Any]:
    """圖上要標的東西：OB/FVG、BOS（主波段突破前一個結構點）、CHoCH（小結構轉向位）、確認 K 棒、失效價"""
    seg = setup["seg"]
    long_ = setup["direction"] == "long"
    a_bar, b_bar = setup["a_bar"], setup["b_bar"]
    bos = structure_marks(setup)["bos"]  # 收盤判定；只有影線穿越的另外標 Sweep
    choch = None
    if is_entry and any("小結構" in c or "CHoCH" in c for c in plan.get("confirms") or []):
        prev3 = seg.iloc[-4:-1]
        choch = float(prev3["high"].max()) if long_ else float(prev3["low"].min())
    limit = plan.get("entry_type") == "回踩限價"
    if limit:  # 限價：沒成交的撤單條件是「先到 TP2」，失效價是成交後的收盤出場價
        cancel_px = plan.get("take_profit2")
    else:
        cancel_px = invalid_px if (not is_entry and invalid_px is not None) else None  # 取消情境指向失效價（不是止損價）
    lab = (f"Limit ({plan.get('entry_r', 0):g})" if limit else "Entry" if is_entry else "Watch")
    return {"zones": plan.get("zones", []), "bos": bos, "choch": choch, "confirm_bar": is_entry,
            "long": long_, "invalid": invalid_px, "entry_label": lab, "cancel_px": cancel_px, "limit": limit,
            "tp1": plan.get("take_profit"), "sl": plan.get("stop_loss"), "entry": plan.get("entry")}


# ==================== 歷史回測（P0） ====================
def fetch_history(exchange: ccxt.Exchange, symbol: str, tf: str, bars: int) -> pd.DataFrame:
    """分頁抓歷史 K 線（只留已收盤的）"""
    tf_ms = TF_MINUTES_MAP[tf] * 60_000
    since = int(time.time() * 1000) - (bars + 5) * tf_ms
    rows: list[list[float]] = []
    while len(rows) < bars + 5:
        chunk = exchange.fetch_ohlcv(symbol, timeframe=tf, since=since, limit=1000)
        if not chunk:
            break
        rows += [r for r in chunk if not rows or r[0] > rows[-1][0]]
        since = int(chunk[-1][0]) + tf_ms
        if len(chunk) < 2 or since > time.time() * 1000:
            break
    return _ohlcv_to_df(rows, tf)


def _trend_at(hdf: pd.DataFrame, close_ms: int, htf: str) -> str:
    """回測用：只看在 close_ms 之前已收盤的大週期 K 線（避免前視偏差）"""
    h_ms = TF_MINUTES_MAP[htf] * 60_000
    sub = hdf[hdf["timestamp"] + h_ms <= close_ms]
    if len(sub) < 55:
        return "range"
    c, e20, e50 = (float(sub[x].iloc[-1]) for x in ("close", "ema20", "ema50"))
    return "up" if c > e50 and e20 > e50 else "down" if c < e50 and e20 < e50 else "range"


def run_backtest(symbol: str, tf: str, bars: int) -> str:
    """
    逐根 K 線往前走（只用當下已收盤資料）：
      A 對照組＝每個波段直接掛 0.618/0.786 限價（不等確認）
      B 正式＝到點位且出現反轉確認才進場（不含 AI 評分與小週期確認，這兩個無法便宜地回測）
    成交模擬：限價觸價成交；同一根同時碰到止損/止盈一律算止損；扣雙邊手續費；同一時間只持有一筆。
    """
    exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
    df = add_indicators(fetch_history(exchange, symbol, tf, bars + PLOT_BARS + 60))
    htf = HTF_MAP.get(tf)
    hdf = add_indicators(fetch_history(exchange, symbol, htf, bars // 4 + 200)) if htf and HTF_FILTER != "off" else None
    tf_ms = TF_MINUTES_MAP[tf] * 60_000
    books: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    open_t: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}  # 和實際推播一樣：未成交的掛單不擋新訊號，有成交部位才擋
    seen: dict[str, set[str]] = {"A": set(), "B": set()}
    start = PLOT_BARS + 60
    print(f"[回測] {symbol} {tf}：{len(df)} 根 K 線，從第 {start} 根開始")
    for i in range(start, len(df)):
        row = df.iloc[i]
        ts, high, low = int(row["timestamp"]), float(row["high"]), float(row["low"])
        # 1) 先用這根 K 線推進持倉（這根是「訊號之後」的 K 線）
        for m in ("A", "B"):
            for t in list(open_t[m]):
                was = t.get("triggered")
                if not t.get("done"):
                    _step_trade(t, ts, high, low, float(row["close"]))
                if t.get("triggered") and not was:  # 一單成交：同幣同週期其他還沒成交的掛單撤掉（一次只拿一筆）
                    for o in open_t[m]:
                        if o is not t and not o.get("triggered") and not o.get("done"):
                            o.update(done=True, outcome="cancel", r=0.0, closed_ms=ts, status="CANCELLED")
                if t.get("done"):
                    fee_r = 2 * FEE_PCT / 100 * t["entry"] / abs(t["entry"] - t["stop_loss"])
                    t["filled"] = bool(t.get("triggered"))
                    t["r"] = t.get("r", 0.0) - (fee_r if t["filled"] else 0.0)
                    books[m].append(t)
                    open_t[m].remove(t)
        # 2) 這根收盤後找新訊號
        window = df.iloc[: i + 1]
        setup = find_fib_setup(window)
        if not setup or "skip" in setup:
            continue
        close_ms = ts + tf_ms
        trend = _trend_at(hdf, close_ms, htf) if hdf is not None else "range"
        d = setup["direction"]
        if (HTF_FILTER == "against" and ((d == "long" and trend == "down") or (d == "short" and trend == "up"))) or (
            HTF_FILTER == "align" and trend != ("up" if d == "long" else "down")
        ):
            continue
        nxt = float(df["open"].iloc[i + 1]) if i + 1 < len(df) else None
        plan = plan_fib_trade(setup, window, next_open=nxt)  # 確認後以下一根開盤成交
        if not plan or "skip" in plan:
            continue
        ok, _ = _validate_trade_plan(d, plan["entry"], plan["stop_loss"], plan.get("rr_target", plan["take_profit"]),
                                     float(row["close"]), setup["atr"], max_entry_atr=99)
        if not ok:
            continue
        sid = f"{setup['a']:.8g}>{setup['b']:.8g}"
        mode = "B" if plan["entry_type"] == "市價進場" else "A"
        score = score_fib(setup, plan, setup["seg"], trend, None)[0]
        if mode == "B" and score < MIN_RULE_SCORE:
            continue
        if any(x.get("triggered") for x in open_t[mode]) or sid in seen[mode]:
            continue
        seen[mode].add(sid)
        open_t[mode].append({
            "direction": d, "entry_type": "回踩限價" if mode == "A" else "市價進場",
            "entry": plan["entry"], "stop_loss": plan["stop_loss"], "take_profit": plan["take_profit"],
            "take_profit2": plan["take_profit2"], "triggered": mode == "B", "triggered_ms": close_ms if mode == "B" else None,
            "expire_ms": close_ms + plan["valid_bars"] * tf_ms, "signal_ms": close_ms, "score": score,
            "outcome": "open", "symbol": symbol, "tf": tf, "ver": STRATEGY_VERSION,
            "invalid_px": setup["levels"].get(FIB_INVALID_LEVEL), "be_px": be_price(plan["entry"], d == "long"),
            "cancel_px": plan["take_profit2"] if plan["entry_type"] == "回踩限價" else None,
        })
    # 輸出
    lines = [f"📈 <b>回測｜{html.escape(symbol)} {tf}</b>（{len(df) - start} 根 K 線，手續費單邊 {FEE_PCT}%）"]
    for m, name in (("A", "對照：直接掛 0.618/0.786"), ("B", "正式：到點位＋反轉確認")):
        lines.append(_perf_line(name, books[m]))
    if books["A"] or books["B"]:  # 樣本外驗證：依時間切分
        cut = int(df["timestamp"].iloc[start] + (df["timestamp"].iloc[-1] - df["timestamp"].iloc[start]) * OOS_SPLIT)
        for m, name in (("A", "對照"), ("B", "正式")):
            ins = [r for r in books[m] if r["signal_ms"] < cut]
            oos = [r for r in books[m] if r["signal_ms"] >= cut]
            lines.append(_perf_line(f"{name}｜樣本內（前 {OOS_SPLIT:.0%}）", ins))
            lines.append(_perf_line(f"{name}｜樣本外（後 {1 - OOS_SPLIT:.0%}）", oos))
    amb = [r for m in ("A", "B") for r in books[m] if r.get("ambiguous")]
    if amb:  # 同一根同時碰到止損與止盈：先後無法判斷
        lines.append(f"⚠️ 有 {len(amb)} 筆同一根 K 線同時碰到止損與止盈，上面一律以不利方向計；排除這些筆後：")
        for m, name in (("A", "對照"), ("B", "正式")):
            lines.append(_perf_line(f"{name}｜排除先後不明", [r for r in books[m] if not r.get("ambiguous")]))
    b_rows = books["B"]
    for lo, hi, nm in ((8, 10, "B 評分 8–10"), (6, 7.99, "B 評分 6–8")):
        rows = [r for r in b_rows if lo <= r["score"] <= hi]
        if rows:
            lines.append(_perf_line(nm, rows))
    lines.append("<i>不含 AI 評分與小週期確認；R＝單筆初始風險。樣本少於 30 筆參考價值有限，請再用不同期間驗證。</i>")
    out_path = Path(f"backtest_{symbol.split('/')[0]}_{tf}.csv")
    pd.DataFrame(books["A"] + books["B"]).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[回測] 交易明細已存到 {out_path}")
    return "\n".join(lines)



def run(ignore_time_window: bool = False) -> None:
    t0 = time.time()
    state = load_state()
    user_query = check_telegram_check_command(state)
    if user_query:
        print(f"[收到 Telegram 指令] {user_query}")
    is_stats = bool(user_query) and user_query.lower().startswith("/stats")
    if is_stats:
        send_telegram_text(build_stats_text(state))
        user_query = None
    force = ignore_time_window or bool(user_query)

    exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
    fallback_cls = getattr(ccxt, FALLBACK_EXCHANGE_ID, None)
    fallback_exchange = fallback_cls({"enableRateLimit": True}) if fallback_cls else None

    status_lines: list[str] = []
    error_lines: list[str] = []
    jobs: list[tuple[str, str, pd.DataFrame, bytes, str]] = []
    if ACCOUNT_BALANCE > 0 and STRATEGY == "fib":  # 倉位計算要用的合約規格與資金費率（拿不到就略過）
        global _PRECISION_EX
        try:
            exchange.load_markets()
            _PRECISION_EX = exchange
            for sym_raw in SYMBOLS:
                sym = sym_raw.strip()
                m = exchange.markets.get(sym)
                if m:
                    _MARKETS[sym] = {"contractSize": m.get("contractSize") or 1,
                                     "min_amount": ((m.get("limits") or {}).get("amount") or {}).get("min")}
                try:
                    _FUNDING[sym] = float(exchange.fetch_funding_rate(sym).get("fundingRate"))
                except Exception:
                    pass
        except Exception as exc:
            print(f"[合約規格] 讀取失敗，倉位不做精度調整: {_redact(str(exc))[:80]}")
    htf_cache: dict[str, str] = {}

    # ---- 第零步：先檢查之前推過的訊號有沒有變化 ----
    try:
        monitor_active_signals(state, exchange, fallback_exchange)
    except Exception as exc:
        print(f"[追蹤失敗] {_redact(str(exc))}")

    # ---- 第一步：先用時鐘判斷哪些週期有新收盤 K 線，只抓需要的（多組同時抓） ----
    todo: list[tuple[str, str]] = []
    for raw_symbol in SYMBOLS:
        symbol = raw_symbol.strip()
        for raw_tf in TIMEFRAMES:
            tf = raw_tf.strip()
            if not symbol or not tf:
                continue
            if not force and nothing_new(state, symbol, tf):
                print(f"[略過] {symbol} {tf} 沒有新的已收盤 K 棒（不抓資料）")
                continue
            todo.append((symbol, tf))
    local = threading.local()

    def _ex() -> tuple[ccxt.Exchange, ccxt.Exchange | None]:
        if not hasattr(local, "ex"):  # 每個執行緒自己的交易所連線（ccxt 物件不保證 thread-safe）
            local.ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
            local.fb = fallback_cls({"enableRateLimit": True}) if fallback_cls else None
        return local.ex, local.fb

    price_cache: dict[str, float | None] = {}

    def prepare(symbol: str, tf: str) -> tuple[str, Any]:
        """回傳 ("job", 資料) / ("status", 文字) / ("skip", None)"""
        ex, fb = _ex()
        short_sym = html.escape(symbol.split("/")[0])
        key = f"{symbol}|{tf}"
        if key in state["sent"]:  # 只有在冷卻名單上才需要現價
            if symbol not in price_cache:
                price_cache[symbol] = fetch_ticker_price(ex, symbol, fb)
            in_cd, prev_pat = is_in_cooldown_precheck(state, symbol, tf, price_cache[symbol])
            if in_cd:
                print(f"[冷卻跳過] {symbol} {tf}")
                return "status", f"• <b>{short_sym} ({tf})</b>：⏳ 冷卻中（{html.escape(prev_pat)}）"
        df = fetch_ohlcv(ex, symbol, tf, limit=CANDLE_LIMIT, fallback_exchange=fb)
        if len(df) < 60:
            return "status", f"• <b>{short_sym} ({tf})</b>：K 線太少（{len(df)} 根），略過"
        if not force and not should_scan(state, df, symbol, tf):
            print(f"[略過] {symbol} {tf} 最新已收盤 K 棒已掃過或收盤太久")
            return "skip", None
        df = add_indicators(df)
        htf_trend = get_htf_trend(ex, fb, symbol, tf, htf_cache) if HTF_FILTER != "off" else "range"
        if HTF2_MAP.get(tf):
            _HTF2[key] = get_htf_trend(ex, fb, symbol, tf, htf_cache, htf=HTF2_MAP[tf])
        last_close = (df["dt"].iloc[-1] + pd.Timedelta(minutes=TF_MINUTES_MAP.get(tf, 30))).tz_convert(TZ_TW)
        print(f"[送分析] {symbol} {tf}（K 棒收盤 {last_close:%m-%d %H:%M}）")
        return "job", (df, htf_trend)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, min(FETCH_WORKERS, len(todo)))) as pool:
            futs = {pool.submit(prepare, s_, t_): (s_, t_) for s_, t_ in todo}
            for fut in as_completed(futs):
                symbol, tf = futs[fut]
                try:
                    kind, val = fut.result()
                except Exception as exc:
                    _record_failure(state, symbol, tf, exc, status_lines, error_lines)
                    continue
                if kind == "status":
                    status_lines.append(val)
                elif kind == "job":
                    df, htf_trend = val
                    state["scanned"][f"{symbol}|{tf}"] = int(df["timestamp"].iloc[-1])
                    chart = render_chart_png(df, symbol, tf, dpi=CHART_DPI_AI) if STRATEGY == "pattern" else b""
                    jobs.append((symbol, tf, df, chart, htf_trend))
    save_state(state)
    print(f"[資料準備完成] {len(jobs)} 組要給 AI 分析，同時跑 {MAX_WORKERS} 組（{time.time() - t0:.0f}s）")

    # ---- 第二步：AI 分析（最花時間，多組同時跑） ----
    analyzer = analyze_combo if STRATEGY == "pattern" else analyze_fib
    with ThreadPoolExecutor(max_workers=max(1, MAX_WORKERS)) as pool:
        futures = {
            pool.submit(analyzer, state, s, tf, df, chart, htf): (s, tf) for s, tf, df, chart, htf in jobs
        }
        for fut in as_completed(futures):
            symbol, tf = futures[fut]
            try:
                status_lines.extend(fut.result())
                state.setdefault("fails", {}).pop(f"{symbol}|{tf}", None)
            except Exception as exc:
                _record_failure(state, symbol, tf, exc, status_lines, error_lines)

    save_state(state)
    print(f"[完成] 總耗時 {time.time() - t0:.0f}s")

    # 同時跑完成順序會亂，依設定的幣種 / 週期順序排好
    sym_order = [x.strip().split("/")[0] for x in SYMBOLS]
    tf_order = [x.strip() for x in TIMEFRAMES]

    def _sort_key(line: str) -> tuple[int, int]:
        m = re.match(r"• <b>(.+?) \((.+?)\)</b>", line)
        if not m:
            return (999, 999)
        s_ = m.group(1)
        t_ = m.group(2)
        return (sym_order.index(s_) if s_ in sym_order else 999, tf_order.index(t_) if t_ in tf_order else 999)

    status_lines.sort(key=_sort_key)
    print("\n".join(re.sub(r"</?\w+>", "", x) for x in status_lines) or "本輪沒有需要掃描的 K 棒。")

    # Telegram 只推訊號；體檢清單只有傳 /check 才發，出錯時只列錯誤項目
    if user_query or error_lines:
        now_tw = datetime.now(TZ_TW).strftime("%m-%d %H:%M")
        header = (
            f"📋 <b>盯盤系統體檢回報（{now_tw} UTC+8）</b>\n"
            f"目前門檻：AI 評分 ≥ <b>{MIN_AI_CONFIDENCE}/10</b>、風報比 ≥ 1:{MIN_RR}\n"
        )
        if user_query:
            header += f"收到指令：「<i>{html.escape(user_query[:30])}</i>」\n\n"
        else:
            header += "⚠️ <b>偵測到部分項目異常：</b>\n\n"
        report_lines = status_lines if user_query else error_lines
        full_text = _safe_join_lines(header, report_lines) if report_lines else header + "本輪沒有需要掃描的 K 棒。"
        send_telegram_text(full_text)


# ==================== AI 回測（要 GEMINI_API_KEY，在 GitHub 上跑） ====================
AI_BT_FIELDS = ("symbol", "tf", "signal_time", "mode", "direction", "trend", "rule_score", "ai_score", "entry", "stop_loss",
                "take_profit", "filled", "outcome", "r", "mfe")


def _collect_bt_signals(exchange: ccxt.Exchange, symbol: str, tf: str, bars: int) -> list[dict[str, Any]]:
    """逐根往前走找訊號（只用當下已收盤資料），每個波段每種進場方式只取第一次，並模擬之後的結果（原版出場）"""
    df = add_indicators(fetch_history(exchange, symbol, tf, bars + PLOT_BARS + 60)).reset_index(drop=True)
    htf = HTF_MAP.get(tf)
    hdf = add_indicators(fetch_history(exchange, symbol, htf, bars // 4 + 200)) if htf and HTF_FILTER != "off" else None
    tf_ms = TF_MINUTES_MAP[tf] * 60_000
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for i in range(PLOT_BARS + 60, len(df) - 1):
        window = df.iloc[: i + 1]
        setup = find_fib_setup(window)
        if not setup or "skip" in setup:
            continue
        close_ms = int(df["timestamp"].iloc[i]) + tf_ms
        trend = _trend_at(hdf, close_ms, htf) if hdf is not None else "range"
        d = setup["direction"]
        if (HTF_FILTER == "against" and ((d == "long" and trend == "down") or (d == "short" and trend == "up"))) or (
            HTF_FILTER == "align" and trend != ("up" if d == "long" else "down")
        ):
            continue
        plan = plan_fib_trade(setup, window, next_open=float(df["open"].iloc[i + 1]))
        if not plan or "skip" in plan:
            continue
        ok, _ = _validate_trade_plan(d, plan["entry"], plan["stop_loss"], plan.get("rr_target", plan["take_profit"]),
                                     float(df["close"].iloc[i]), setup["atr"], max_entry_atr=99)
        if not ok:
            continue
        mode = "B" if plan["entry_type"] == "市價進場" else "A"
        key = (mode, f"{setup['a']:.8g}>{setup['b']:.8g}")
        if key in seen:
            continue
        seen.add(key)
        t = {"direction": d, "entry_type": "回踩限價" if mode == "A" else "市價進場",
             "entry": plan["entry"], "stop_loss": plan["stop_loss"], "take_profit": plan["take_profit"],
             "take_profit2": plan["take_profit2"], "triggered": mode == "B", "triggered_ms": close_ms if mode == "B" else None,
             "expire_ms": close_ms + plan["valid_bars"] * tf_ms, "invalid_px": setup["levels"].get(FIB_INVALID_LEVEL),
             "be_px": be_price(plan["entry"], d == "long"), "outcome": "open",
             "cancel_px": plan["take_profit2"] if plan["entry_type"] == "回踩限價" else None}
        for j in range(i + 1, len(df)):
            row = df.iloc[j]
            _step_trade(t, int(row["timestamp"]), float(row["high"]), float(row["low"]), float(row["close"]))
            if t.get("done"):
                break
        if not t.get("done"):
            continue  # 還沒結束的不算
        filled = bool(t.get("triggered"))
        fee_r = 2 * FEE_PCT / 100 * t["entry"] / abs(t["entry"] - t["stop_loss"]) if filled else 0.0
        out.append({"symbol": symbol, "tf": tf, "i": i, "df": df, "setup": setup, "plan": plan, "trend": trend, "mode": mode,
                    "signal_time": datetime.fromtimestamp(close_ms / 1000, TZ_TW).strftime("%Y-%m-%d %H:%M"),
                    "direction": d, "rule_score": score_fib(setup, plan, setup["seg"], trend, None)[0],
                    "entry": plan["entry"], "stop_loss": plan["stop_loss"], "take_profit": plan["take_profit"],
                    "filled": filled, "outcome": t.get("outcome"), "r": round(t.get("r", 0.0) - fee_r, 3),
                    "mfe": round(t.get("mfe", 0.0), 2)})
    print(f"[AI 回測] {symbol} {tf}：找到 {len(out)} 個已結束的訊號", flush=True)
    return out


def _ai_score_signal(sig: dict[str, Any]) -> int | None:
    setup, plan, window = sig["setup"], sig["plan"], sig["df"].iloc[: sig["i"] + 1]
    fib_draw = {"levels": setup["levels"], "a_bar": setup["a_bar"], "b_bar": setup["b_bar"]}
    b1, b2, b3 = plan["bars"]
    proj = [pt for pt in [(b1, plan["entry"], "Entry" if sig["mode"] == "B" else "Watch"), (b1 + b2, plan["take_profit"], "TP1"),
                          (b1 + b2 + b3, plan["take_profit2"], "TP2")] if pt[0] > 0]
    try:
        with _render_lock:
            chart = render_chart_png(window, sig["symbol"], sig["tf"], entry=plan["entry"], stop_loss=plan["stop_loss"],
                                     take_profit=plan["take_profit"], fib=fib_draw, dpi=CHART_DPI_AI,
                                     take_profit2=plan["take_profit2"], projection=proj)
        rv = fib_ai_review(sig["symbol"], sig["tf"], window, chart, setup, plan, sig["trend"])
        return max(0, min(10, _to_int(rv.get("risk_score"), 0)))
    except Exception as e:  # noqa: BLE001
        print(f"[AI 回測] {sig['symbol']} {sig['tf']} {sig['signal_time']} AI 失敗：{_redact(str(e))[:120]}")
        return None


def _wr_line(name: str, rows: list[dict[str, Any]]) -> str:
    f = [r for r in rows if r["filled"]]
    if not f:
        return f"• {name}：{len(rows)} 筆，沒有成交"
    w = sum(r["r"] > 0 for r in f)
    exp = sum(r["r"] for r in f) / len(f)
    return f"• {name}：成交 {len(f)} 筆，勝率 {w / len(f):.0%}，平均每筆 {exp:+.2f}R，合計 {sum(r['r'] for r in f):+.1f}R"


def run_backtest_ai(symbols: list[str], tfs: list[str], bars: int, samples: int, seed: int = 7) -> str:
    """
    抽樣歷史訊號 → 用「當時」的圖（只到訊號那根）請 AI 打分 → 依 AI 分數分組看勝率。
    出場用原版規則（和 --backtest 相同）。AI 每筆都會呼叫一次，samples 控制總呼叫次數。
    """
    import random
    if not GEMINI_API_KEY:
        raise SystemExit("❌ 沒有讀到 GEMINI_API_KEY：請到 GitHub 專案 Settings → Secrets and variables → Actions 確認名稱完全一樣")
    exs = [getattr(ccxt, x)({"enableRateLimit": True}) for x in (EXCHANGE_ID, FALLBACK_EXCHANGE_ID) if x and hasattr(ccxt, x)]
    sigs: list[dict[str, Any]] = []
    fails = []
    print(f"[AI 回測] 開始：{symbols} × {tfs}，每組 {bars} 根，抽 {samples} 筆", flush=True)
    for sym in symbols:
        for tf in tfs:
            got = False
            for k in range(4):  # 主交易所試 2 次、備援試 2 次
                ex = exs[min(k // 2, len(exs) - 1)]
                try:
                    sigs += _collect_bt_signals(ex, sym, tf, bars)
                    got = True
                    break
                except Exception as e:  # noqa: BLE001  交易所限流或擋 IP 就等一下／換備援
                    print(f"[AI 回測] {sym} {tf} 用 {ex.id} 抓資料失敗（{type(e).__name__}: {str(e)[:120]}），10 秒後重試", flush=True)
                    time.sleep(10)
            if not got:
                fails.append(f"{sym} {tf}")
            time.sleep(1)
    if not sigs:
        raise SystemExit(f"❌ 一個訊號都沒抓到（失敗：{'、'.join(fails) or '無'}）。請把這次執行的完整紀錄傳給我。")
    random.Random(seed).shuffle(sigs)
    pick = sigs[:samples]
    print(f"[AI 回測] 共 {len(sigs)} 個訊號，抽 {len(pick)} 個給 AI 打分", flush=True)
    with ThreadPoolExecutor(max_workers=AI_BT_WORKERS) as pool:
        scores = list(pool.map(_ai_score_signal, pick))
    if pick and not any(sc is not None for sc in scores):
        raise SystemExit("❌ AI 全部打分失敗（多半是 Gemini 金鑰或額度問題），請看上面的錯誤訊息")
    rows = []
    for sg, sc in zip(pick, scores):
        if sc is None:
            continue
        r = {k: sg.get(k) for k in AI_BT_FIELDS}
        r["ai_score"] = sc
        rows.append(r)
    pd.DataFrame(rows, columns=list(AI_BT_FIELDS)).to_csv("backtest_ai.csv", index=False, encoding="utf-8-sig")
    lines = [f"🤖 <b>AI 回測</b>（{len(rows)} 筆有 AI 分數；{'、'.join(s.split('/')[0] for s in symbols)}｜{'/'.join(tfs)}；原版出場、已扣手續費）"]
    for mode, nm in (("B", "確認後進場（正式推播）"), ("A", "觀察價限價")):
        mr = [r for r in rows if r["mode"] == mode]
        if not mr:
            continue
        lines.append(f"\n<b>{nm}</b>")
        lines.append(_wr_line("全部（不看 AI）", mr))
        for lo in (6, 7, 8):
            lines.append(_wr_line(f"AI ≥ {lo}", [r for r in mr if r["ai_score"] >= lo]))
        lines.append(_wr_line("AI ≤ 5", [r for r in mr if r["ai_score"] <= 5]))
        lines.append(_wr_line(f"AI ≥ {MIN_AI_CONFIDENCE} 且規則 ≥ {MIN_RULE_SCORE:g}（現在實際推播的門檻）",
                              [r for r in mr if r["ai_score"] >= MIN_AI_CONFIDENCE and r["rule_score"] >= MIN_RULE_SCORE]))
    lines.append("\n<i>AI 只看得到訊號那根為止的圖。樣本少於 30 筆的分組參考價值有限。明細在 backtest_ai.csv。</i>")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crypto AI Fibonacci Watcher")
    parser.add_argument("--test", action="store_true", help="忽略掃描時機限制，強制掃描一次")
    parser.add_argument("--backtest", action="store_true", help="跑歷史回測（不呼叫 AI，不推 Telegram）")
    parser.add_argument("--symbol", default="ETH/USDT:USDT", help="回測幣種")
    parser.add_argument("--tf", default="1h", help="回測週期")
    parser.add_argument("--bars", type=int, default=3000, help="回測幾根 K 線")
    parser.add_argument("--backtest-ai", action="store_true", help="AI 回測：抽樣歷史訊號給 AI 打分，看各分數段勝率（要 GEMINI_API_KEY）")
    parser.add_argument("--symbols", default="", help="AI 回測幣種，逗號分隔（預設用 SYMBOLS）")
    parser.add_argument("--tfs", default="30m,1h,4h", help="AI 回測週期，逗號分隔")
    parser.add_argument("--samples", type=int, default=200, help="AI 回測抽幾筆（＝呼叫 AI 次數）")
    parser.add_argument("--events", action="store_true", help="把逐筆事件紀錄匯出成 events.csv（回放核對用）")
    args = parser.parse_args()
    if args.events:
        ev = load_state().get("events", [])
        pd.DataFrame(ev).to_csv("events.csv", index=False, encoding="utf-8-sig")
        print(f"已匯出 {len(ev)} 筆事件到 events.csv")
    elif args.backtest_ai:
        syms = [x.strip() for x in (args.symbols or ",".join(SYMBOLS)).split(",") if x.strip()]
        print(re.sub(r"</?\w+>", "", run_backtest_ai(syms, [x.strip() for x in args.tfs.split(",") if x.strip()], args.bars, args.samples)))
    elif args.backtest:
        print(re.sub(r"</?\w+>", "", run_backtest(args.symbol, args.tf, args.bars)))
    else:
        run(ignore_time_window=args.test)
