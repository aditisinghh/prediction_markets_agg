"""
Kalshi API integration for fetching active prediction markets.
"""

from typing import List, Dict, Optional
import os
import json
from datetime import datetime


def get_kalshi_active_markets(
    limit: Optional[int] = None,
    status: str = "open",
    cursor: Optional[str] = None,
    private_key_path: Optional[str] = None,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None
) -> Dict:
    """
    Query the Kalshi API to get active prediction markets and relevant information.
    
    Args:
        limit: Maximum number of markets to return (optional)
        status: Market status filter (default: "open"). Options: "open", "closed", "all"
        cursor: Pagination cursor for retrieving more results (optional)
        private_key_path: Path to RSA private key file for authentication (optional)
        api_key: API key for authentication (optional, alternative to private key)
        api_secret: API secret for authentication (optional, used with api_key)
    
    Returns:
        Dictionary containing:
            - markets: List of market dictionaries with relevant information
            - cursor: Pagination cursor for next page (if available)
            - total_count: Total number of markets matching the query
    
    Each market dictionary includes:
        - ticker: Market ticker symbol
        - title: Market question/title
        - subtitle: Market subtitle/description
        - status: Market status (open, closed, etc.)
        - yes_bid: Current yes bid price
        - yes_ask: Current yes ask price
        - no_bid: Current no bid price
        - no_ask: Current no ask price
        - last_price: Last traded price
        - volume: Trading volume
        - open_time: Market open time
        - close_time: Market close time
        - category: Market category
        - series_ticker: Series ticker if part of a series
    """
    try:
        from kalshi_python import Configuration, KalshiClient
        from kalshi_python.api.markets_api import MarketsApi
    except ImportError:
        return {
            "markets": [],
            "cursor": None,
            "total_count": 0,
            "error": "kalshi-python package not installed. Install with: pip install kalshi-python",
            "raw_response": None
        }
    
    try:
        # Configure the client
        config = Configuration(
            host="https://api.elections.kalshi.com/trade-api/v2"
        )
        
        # Initialize the client
        client = KalshiClient(config)
        
        # Authenticate if credentials provided
        if private_key_path and os.path.exists(private_key_path):
            with open(private_key_path, 'r') as f:
                private_key = f.read()
            client.private_key_pem = private_key
        elif api_key and api_secret:
            client.api_key_id = api_key
            # Note: API secret handling may vary - check Kalshi SDK docs
        
        # Get markets API instance
        markets_api = MarketsApi(client)
        
        # Build parameters for market query
        params = {}
        if status and status != "all":
            params["status"] = status
        if limit:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        
        # Fetch markets using the SDK
        response = markets_api.get_markets(**params)
        
        # Extract and format market information
        markets = []
        markets_data = response.markets if hasattr(response, 'markets') else []
        
        for market in markets_data:
            # Handle both object attributes and dictionary access
            market_info = {
                "ticker": getattr(market, "ticker", None),
                "title": getattr(market, "title", None),
                "subtitle": getattr(market, "subtitle", None),
                "status": getattr(market, "status", None),
                "yes_bid": getattr(market, "yes_bid", None),
                "yes_ask": getattr(market, "yes_ask", None),
                "no_bid": getattr(market, "no_bid", None),
                "no_ask": getattr(market, "no_ask", None),
                "last_price": getattr(market, "last_price", None),
                "volume": getattr(market, "volume", None),
                "open_time": str(getattr(market, "open_time", None)) if hasattr(market, "open_time") else None,
                "close_time": str(getattr(market, "close_time", None)) if hasattr(market, "close_time") else None,
                "category": getattr(market, "category", None),
                "series_ticker": getattr(market, "series_ticker", None),
                "market_type": getattr(market, "market_type", None),
                "strike_price": getattr(market, "strike_price", None),
                "expiration_time": str(getattr(market, "expiration_time", None)) if hasattr(market, "expiration_time") else None,
            }
            markets.append(market_info)
        
        result_cursor = getattr(response, "cursor", None)
        
        return {
            "markets": markets,
            "cursor": result_cursor,
            "total_count": len(markets),
            "raw_response": response
        }
    
    except Exception as e:
        return {
            "markets": [],
            "cursor": None,
            "total_count": 0,
            "error": str(e),
            "raw_response": None
        }


def get_kalshi_active_markets_simple(
    limit: Optional[int] = None,
    status: str = "open"
) -> Dict:
    """
    Simplified version that attempts to use public endpoints.
    This is a fallback if the SDK approach doesn't work.
    
    Args:
        limit: Maximum number of markets to return (optional)
        status: Market status filter (default: "open")
    
    Returns:
        Dictionary containing markets and metadata
    """
    import requests
    
    # Try public endpoint
    url = "https://trading-api.kalshi.com/trade-api/v2/markets"
    
    params = {}
    if status and status != "all":
        params["status"] = status
    if limit:
        params["limit"] = limit
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        markets = []
        for market in data.get("markets", []):
            market_info = {
                "ticker": market.get("ticker"),
                "title": market.get("title"),
                "subtitle": market.get("subtitle"),
                "status": market.get("status"),
                "yes_bid": market.get("yes_bid"),
                "yes_ask": market.get("yes_ask"),
                "no_bid": market.get("no_bid"),
                "no_ask": market.get("no_ask"),
                "last_price": market.get("last_price"),
                "volume": market.get("volume"),
                "open_time": market.get("open_time"),
                "close_time": market.get("close_time"),
                "category": market.get("category"),
                "series_ticker": market.get("series_ticker"),
                "market_type": market.get("market_type"),
                "strike_price": market.get("strike_price"),
                "expiration_time": market.get("expiration_time"),
            }
            markets.append(market_info)
        
        return {
            "markets": markets,
            "cursor": data.get("cursor"),
            "total_count": len(markets),
            "raw_response": data
        }
    
    except requests.exceptions.RequestException as e:
        return {
            "markets": [],
            "cursor": None,
            "total_count": 0,
            "error": str(e),
            "raw_response": None
        }


def get_all_kalshi_active_markets(
    status: str = "open",
    max_markets: Optional[int] = None,
    **kwargs
) -> List[Dict]:
    """
    Get all markets from Kalshi by paginating through all results.
    
    Args:
        status: Market status filter (default: "open"). Use "all" for all markets
        max_markets: Maximum number of markets to fetch (None = all)
        **kwargs: Additional arguments passed to get_kalshi_active_markets
    
    Returns:
        List of all market dictionaries
    """
    all_markets = []
    cursor = None
    
    while True:
        if max_markets and len(all_markets) >= max_markets:
            all_markets = all_markets[:max_markets]
            break
        
        limit = 1000
        if max_markets:
            limit = min(limit, max_markets - len(all_markets))
        
        result = get_kalshi_active_markets(limit=limit, status=status, cursor=cursor, **kwargs)
        
        if "error" in result:
            print(f"Error fetching markets: {result['error']}")
            break
        
        all_markets.extend(result["markets"])
        
        if not result.get("cursor"):
            break
        
        cursor = result["cursor"]
    
    return all_markets


if __name__ == "__main__":
    # Example usage - fetch as many active Kalshi markets as possible
    print("Fetching active Kalshi markets (all pages)...")

    private_key_path = "kakhi_private.txt.bak"
    markets = []
    if os.path.exists(private_key_path):
        print("Using private key for authentication...")
        markets = get_all_kalshi_active_markets(status="open", private_key_path=private_key_path)
    else:
        print("No private key found, trying simple public endpoint (may be limited)...")
        simple_result = get_kalshi_active_markets_simple(limit=1000, status="open")
        if "error" in simple_result:
            print(f"Error: {simple_result['error']}")
            exit(1)
        markets = simple_result.get("markets", [])

    total_count = len(markets)
    print(f"\nFetched {total_count} active Kalshi markets")

    if total_count == 0:
        exit(0)

    # Save to JSON file
    output_file_json = "kalshi_markets.json"
    save_data = {
        "timestamp": datetime.now().isoformat(),
        "total_count": total_count,
        "markets": markets
    }

    with open(output_file_json, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    print(f"Saved {total_count} markets to {output_file_json}")

    # Also save a human-readable text file
    output_file_txt = "kalshi_markets.txt"
    with open(output_file_txt, 'w', encoding='utf-8') as f:
        f.write(f"Kalshi Active Markets - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Markets: {total_count}\n")
        f.write("=" * 80 + "\n\n")

        for i, market in enumerate(markets, 1):
            f.write(f"{i}. {market.get('title', 'N/A')}\n")
            f.write(f"   Ticker: {market.get('ticker', 'N/A')}\n")
            if market.get('subtitle'):
                f.write(f"   Subtitle: {market.get('subtitle')}\n")
            f.write(f"   Status: {market.get('status', 'N/A')}\n")
            if market.get('yes_bid') is not None:
                f.write(f"   Yes Bid/Ask: {market.get('yes_bid')}/{market.get('yes_ask')}\n")
            if market.get('no_bid') is not None:
                f.write(f"   No Bid/Ask: {market.get('no_bid')}/{market.get('no_ask')}\n")
            if market.get('last_price') is not None:
                f.write(f"   Last Price: {market.get('last_price')}\n")
            if market.get('volume') is not None:
                f.write(f"   Volume: {market.get('volume')}\n")
            if market.get('category'):
                f.write(f"   Category: {market.get('category')}\n")
            if market.get('close_time'):
                f.write(f"   Close Time: {market.get('close_time')}\n")
            f.write("\n" + "-" * 80 + "\n\n")

    print(f"Saved human-readable format to {output_file_txt}")

    # Print summary to console
    print("\nFirst few markets:")
    for i, market in enumerate(markets[:5], 1):
        print(f"\n{i}. {market.get('title', 'N/A')}")
        print(f"   Ticker: {market.get('ticker', 'N/A')}")
        if market.get('yes_bid') is not None:
            print(f"   Yes Bid/Ask: {market.get('yes_bid')}/{market.get('yes_ask')}")
        if market.get('no_bid') is not None:
            print(f"   No Bid/Ask: {market.get('no_bid')}/{market.get('no_ask')}")
        if market.get('last_price') is not None:
            print(f"   Last Price: {market.get('last_price')}")
        if market.get('volume') is not None:
            print(f"   Volume: {market.get('volume')}")
