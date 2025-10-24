import requests
import json
from langchain_core.tools import tool
import os

API_URL = "https://financialmodelingprep.com/stable/quote"

@tool
def get_stock_quote_tool(ticker: str = "TSLA") -> str:
    """
    Get the latest stock quote for a given ticker symbol.
    
    Returns real-time stock market data including price, change, volume,
    market cap, and other key metrics for investment analysis.
    
    Args:
        ticker: Stock ticker symbol (e.g., "TSLA", "AAPL", "MSFT"). Defaults to "TSLA".
        
    Returns:
        Formatted string with comprehensive stock quote information
    """
    return get_formatted_stock_quote(ticker)
def get_stock_quote(ticker: str) -> dict:
    API_KEY = os.getenv("FMP_API_KEY")
    params = {
        "symbol": ticker.upper(),
        "apikey": API_KEY
    }
    response = requests.get(API_URL, params=params)
    response.raise_for_status()
    data = response.json()
    if not data:
        return {"error": f"No data found for ticker '{ticker}'."}
    return data[0]

def format_nice_output(stock_data: dict) -> str:
    if "error" in stock_data:
        return stock_data["error"]
    lines = [
        f"Symbol: {stock_data.get('symbol', 'N/A')}",
        f"Name: {stock_data.get('name', 'N/A')}",
        f"Price: ${stock_data.get('price', 'N/A')}",
        f"Change: {stock_data.get('change', 'N/A')}",
        f"Change %: {stock_data.get('changesPercentage', 'N/A')}%",
        f"Day Low: ${stock_data.get('dayLow', 'N/A')}",
        f"Day High: ${stock_data.get('dayHigh', 'N/A')}",
        f"Year Low: ${stock_data.get('yearLow', 'N/A')}",
        f"Year High: ${stock_data.get('yearHigh', 'N/A')}",
        f"Volume: {stock_data.get('volume', 'N/A')}",
        f"Market Cap: {stock_data.get('marketCap', 'N/A')}",
        f"Exchange: {stock_data.get('exchange', 'N/A')}",
    ]
    return "\n".join(lines)

def get_formatted_stock_quote(ticker: str) -> str:
    stock_data = get_stock_quote(ticker)
    return format_nice_output(stock_data)

# Example usage:
if __name__ == "__main__":
    ticker = input("Enter ticker symbol: ").strip()
    print(get_formatted_stock_quote(ticker))