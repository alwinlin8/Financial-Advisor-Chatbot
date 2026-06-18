import os
import re
from dotenv import load_dotenv
import gradio as gr
from openai import OpenAI
import yfinance as yf
import json
from datetime import datetime, timedelta

load_dotenv(override=True)

# ── Google AI via OpenAI-compat SDK ──────────────────────────────────────────
# API_KEY = os.getenv("GOOGLE_API_KEY")
API_KEY = 'ollama'
if not API_KEY:
    raise RuntimeError("Missing environment variable GOOGLE_API_KEY. Set it in a .env file or in the shell environment.")

client = OpenAI(
    api_key=API_KEY,
    # base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    base_url="http://localhost:11434/v1/",
)
# MODEL = "gemini-3.5-flash"
MODEL = "gpt-oss:latest"

def resolve_ticker_from_message(user_message: str) -> list[str]:
    """Ask Gemini to extract ticker symbols from a free-text message."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a financial ticker resolver. "
                    "Extract all stock ticker symbols mentioned or implied in the user message. "
                    "Return ONLY a JSON array of uppercase ticker strings, e.g. [\"AAPL\", \"PLTR\"]. "
                    "If none are found, return []. No explanation, no markdown."
                ),
            },
            {"role": "user", "content": user_message},
        ],
        temperature=0,
        max_tokens=50,
    )
    raw = response.choices[0].message.content.strip()
    try:
        tickers = json.loads(raw)
        return [t for t in tickers if isinstance(t, str)]
    except Exception:
        return []
# ── Yahoo Finance helpers ─────────────────────────────────────────────────────

def get_stock_news(ticker: str, max_items: int = 3) -> list[dict]:
    """Fetch recent news headlines for a ticker via yfinance."""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news or []
        results = []
        for item in news[:max_items]:
            raw_content = item.get("content", {})
            content = raw_content if isinstance(raw_content, dict) else {}

            title = content.get("title", item.get("title", "No title"))
            summary = content.get("summary", item.get("summary", ""))
            provider = (
                content.get("provider", {}).get("displayName", "")
                or item.get("publisher", "Unknown source")
            )
            pub_ts = content.get("pubDate") or item.get("providerPublishTime") or item.get("pubDate")
            if isinstance(pub_ts, (int, float)):
                pub_date = datetime.utcfromtimestamp(pub_ts).strftime("%b %d, %Y")
            elif isinstance(pub_ts, str):
                pub_date = pub_ts[:10]
            else:
                pub_date = "Recent"

            canonical = content.get("canonicalUrl")
            if isinstance(canonical, dict):
                link = canonical.get("url", "") or item.get("link", "")
            else:
                link = canonical or item.get("link", "")

            results.append({
                "title": title,
                "summary": summary,
                "source": provider,
                "date": pub_date,
                "url": link,
            })
        return results
    except Exception as e:
        return [{"error": str(e)}]


def get_stock_info(ticker: str) -> dict:
    """Fetch basic info + recent price for a ticker."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        hist = stock.history(period="5d")
        price_data = {}
        if not hist.empty:
            latest = hist.iloc[-1]
            prev   = hist.iloc[-2] if len(hist) > 1 else hist.iloc[-1]
            change = latest["Close"] - prev["Close"]
            pct    = (change / prev["Close"]) * 100
            price_data = {
                "current_price": round(latest["Close"], 2),
                "change": round(change, 2),
                "change_pct": round(pct, 2),
                "volume": int(latest["Volume"]),
            }
        return {
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap"),
            "description": info.get("longBusinessSummary", "")[:400],
            **price_data,
        }
    except Exception as e:
        return {"error": str(e)}


def get_general_market_news(max_items: int = 8) -> list[dict]:
    """Fetch broad market news via major index tickers."""
    tickers = ["^GSPC", "^DJI", "^IXIC", "BTC-USD"]
    seen, results = set(), []
    for t in tickers:
        for item in get_stock_news(t, max_items=4):
            title = item.get("title", "")
            if title and title not in seen:
                seen.add(title)
                results.append(item)
        if len(results) >= max_items:
            break
    return results[:max_items]

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are FinanceBot, a friendly and knowledgeable financial news assistant.

Your job:
1. Ask the user which stock(s) they want to learn about, OR offer a general market overview.
2. When given stock data, provide a clear, concise summary: recent news highlights, price movement, and key context.
3. After summarizing, always ask: "Would you like to explore any other stocks, or shall I give you a broader market overview?"

Guidelines:
- Be conversational but professional.
- Highlight the most impactful news (earnings, partnerships, regulatory moves, macro risks).
- When summarizing general market news, group themes (e.g. tech, rates, commodities).
- Always interpret data you receive in <stock_data> or <market_data> XML tags.
- Never make specific buy/sell recommendations — you provide information, not advice.
- Keep summaries under 300 words unless the user asks for more detail.
- Format output with clear sections using bold headers when useful.

Start by warmly greeting the user and asking what they'd like to know."""

# ── Data injection ────────────────────────────────────────────────────────────
 
STOPWORDS = {"I", "A", "THE", "AND", "OR", "IS", "IT", "ME", "MY",
             "IN", "ON", "AT", "TO", "NO", "BE", "DO", "GO"}
 
NAME_MAP = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL",
    "alphabet": "GOOGL", "amazon": "AMZN", "meta": "META",
    "tesla": "TSLA", "nvidia": "NVDA", "netflix": "NFLX",
    "disney": "DIS", "intel": "INTC", "amd": "AMD",
    "bitcoin": "BTC-USD", "ethereum": "ETH-USD",
    "sp500": "^GSPC", "s&p": "^GSPC", "dow": "^DJI", "nasdaq": "^IXIC",
}
 
GENERAL_KEYWORDS = [
    "general", "market", "overall", "economy", "finance world",
    "what's happening", "whats happening", "overview", "broad",
    "everything", "in general",
]

# ── Core chat function ────────────────────────────────────────────────────────

def fetch_and_inject_data(user_message: str) -> str:
     msg_lower = user_message.lower()
 
     if any(kw in msg_lower for kw in GENERAL_KEYWORDS):
        news = get_general_market_news()
        return f"<market_data>{json.dumps(news, indent=2)}</market_data>"
 
     tickers_found = re.findall(r'\b([A-Z]{1,5})\b', user_message)
     for name, ticker in NAME_MAP.items():
        if name in msg_lower:
            tickers_found.append(ticker)
 
     seen, unique_tickers = set(), []
     for t in tickers_found:
        if t not in seen and t not in STOPWORDS:
            seen.add(t)
            unique_tickers.append(t)
 
     if not unique_tickers:
        unique_tickers = resolve_ticker_from_message(user_message)

     if not unique_tickers:
        return ""   # genuinely no stock mentioned
 
     context_parts = []
     for ticker in unique_tickers[:3]:
        info = get_stock_info(ticker)
        news = get_stock_news(ticker)
        # Fixed: single well-formed XML block per ticker
        context_parts.append(
            f"<stock_data ticker='{ticker}'>"
            f"<info>{json.dumps(info, indent=2)}</info>"
            f"<news>{json.dumps(news, indent=2)}</news>"
            f"</stock_data>"
        )
 
     return "\n".join(context_parts)


def chat(user_message: str, history: list[dict]):
    """Yields partial assistant reply strings as they stream in."""
    if not user_message.strip():
        return
 
    injected_data = fetch_and_inject_data(user_message)
 
    augmented_user_msg = user_message
    if injected_data:
        augmented_user_msg = (
            f"{user_message}\n\n"
            f"[System: Live Yahoo Finance data for your reference:]\n"
            f"{injected_data}"
        )
 
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": augmented_user_msg})
 
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
            stream=True,
        )
        partial = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            partial += delta
            yield partial
    except Exception as e:
        yield f"⚠️ Error: {e}"

# ── Gradio UI ─────────────────────────────────────────────────────────────────

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace"],
).set(
    body_background_fill="#0f172a",
    body_background_fill_dark="#0f172a",
    block_background_fill="#1e293b",
    block_background_fill_dark="#1e293b",
    block_border_color="#334155",
    block_border_color_dark="#334155",
    input_background_fill="#0f172a",
    input_background_fill_dark="#0f172a",
    input_border_color="#334155",
    input_border_color_dark="#334155",
    button_primary_background_fill="#10b981",
    button_primary_background_fill_dark="#10b981",
    button_primary_background_fill_hover="#059669",
    button_primary_text_color="#ffffff",
    body_text_color="#e2e8f0",
    body_text_color_dark="#e2e8f0",
    block_title_text_color="#94a3b8",
    block_label_text_color="#94a3b8",
)

CSS = """
/* ── global ── */
body, .gradio-container { background: #0f172a !important; }

/* ── header ── */
#header {
    text-align: center;
    padding: 2rem 1rem 1rem;
    border-bottom: 1px solid #1e293b;
    margin-bottom: 1rem;
}
#header h1 {
    font-size: 2rem;
    font-weight: 700;
    color: #10b981;
    letter-spacing: -0.03em;
    margin: 0 0 0.25rem;
}
#header p {
    color: #64748b;
    font-size: 0.9rem;
    margin: 0;
}

/* ── chatbot ── */
#chatbot {
    border-radius: 12px;
    border: 1px solid #334155 !important;
}
#chatbot .message.user { background: #1e3a5f !important; }
#chatbot .message.bot  { background: #1e293b !important; }

/* ── input row ── */
#input-row {
    gap: 0.5rem;
    align-items: flex-end;
}

/* ── send button ── */
#send-btn {
    min-width: 90px;
    background: #10b981 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600;
    color: #fff !important;
    transition: background 0.15s;
}
#send-btn:hover { background: #059669 !important; }

/* ── clear button ── */
#clear-btn {
    min-width: 90px;
    background: transparent !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
    transition: border-color 0.15s, color 0.15s;
}
#clear-btn:hover { border-color: #ef4444 !important; color: #ef4444 !important; }

/* ── suggestion chips ── */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; }
.chip {
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    background: #1e293b;
    border: 1px solid #334155;
    color: #94a3b8;
    font-size: 0.78rem;
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s;
}
.chip:hover { border-color: #10b981; color: #10b981; }

/* ── disclaimer ── */
#disclaimer {
    text-align: center;
    font-size: 0.72rem;
    color: #475569;
    padding: 0.75rem 0 0.25rem;
}
"""

INITIAL_MESSAGE = [
    {
        "role": "assistant",
        "content": (
            "👋 Welcome to **FinanceBot** — your real-time stock & market news assistant!\n\n"
            "I can help you with:\n"
            "- 📈 **Stock deep-dives** — latest news, price moves & context for any ticker\n"
            "- 🌍 **General market overview** — what's moving markets right now\n\n"
            "Which stock are you curious about today, or would you like a general market summary?"
        ),
    }
]

SUGGESTIONS = [
    "Tell me about NVIDIA", "What's happening with Apple?",
    "Give me a general market overview", "How is Tesla doing?",
    "Latest Bitcoin news", "Summarize Meta and Amazon",
]


def build_ui():
    with gr.Blocks(title="FinanceBot") as demo:

        # ── header ──
        gr.HTML("""
        <div id="header">
            <h1>📊 FinanceBot</h1>
            <p>Real-time stock news &amp; market summaries powered by Yahoo Finance</p>
        </div>
        """)

        # ── chat history state ──
        history_state = gr.State(INITIAL_MESSAGE)

        # ── chatbot display ──
        chatbot = gr.Chatbot(
            value=INITIAL_MESSAGE,
            elem_id="chatbot",
            height=520,
            show_label=False,
            layout="bubble",
            avatar_images=(None, "https://em-content.zobj.net/source/google/387/bar-chart_1f4ca.png"),
            render_markdown=True,
        )

        # ── suggestion chips ──
        chip_html = "<div class='chip-row'>" + "".join(
            f"<span class='chip' onclick=\"document.querySelector('#msg-input textarea').value='{s}'; "
            f"document.querySelector('#msg-input textarea').dispatchEvent(new Event('input'))\">{s}</span>"
            for s in SUGGESTIONS
        ) + "</div>"
        gr.HTML(chip_html)

        # ── input row ──
        with gr.Row(elem_id="input-row"):
            msg_input = gr.Textbox(
                placeholder="Ask about a stock (e.g. AAPL, Tesla) or the general market…",
                show_label=False,
                lines=1,
                max_lines=3,
                scale=8,
                elem_id="msg-input",
            )
            send_btn  = gr.Button("Send ➤", variant="primary", scale=1, elem_id="send-btn")
            clear_btn = gr.Button("Clear",  variant="secondary", scale=1, elem_id="clear-btn")

        gr.HTML('<div id="disclaimer">FinanceBot is for informational purposes only — not financial advice.</div>')

        # ── event wiring ──
        def respond(user_msg, history):
            # Stream each chunk from chat() to Gradio outputs
            for partial_response in chat(user_msg, history):
                new_history = history + [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": partial_response},
                ]
                yield "", new_history, new_history

        def clear_chat():
            return INITIAL_MESSAGE, INITIAL_MESSAGE

        send_btn.click(
            respond,
            inputs=[msg_input, history_state],
            outputs=[msg_input, chatbot, history_state],
        )
        msg_input.submit(
            respond,
            inputs=[msg_input, history_state],
            outputs=[msg_input, chatbot, history_state],
        )
        clear_btn.click(
            clear_chat,
            outputs=[chatbot, history_state],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(share=True, theme=THEME, css=CSS)
