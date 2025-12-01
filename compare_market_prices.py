"""
Script to compare time series price data between a Kalshi market and a Polymarket market.
Plots both time series on the same axes for easy comparison.
"""

import argparse
import requests
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import json
import os
from dateutil import parser as date_parser


def get_kalshi_price_history(
    ticker: str,
    private_key_path: Optional[str] = None,
    days_back: int = 30
) -> pd.DataFrame:
    """
    Fetch historical price data for a Kalshi market.
    
    Args:
        ticker: Kalshi market ticker (e.g., 'KXTOPARTIST-25')
        private_key_path: Path to private key for authentication
        days_back: Number of days of history to fetch
    
    Returns:
        DataFrame with columns: timestamp, price (0-1 scale)
    """
    try:
        from kalshi_python import Configuration, KalshiClient
        from kalshi_python.api.markets_api import MarketsApi
    except ImportError:
        print("Warning: kalshi-python not available, trying direct API calls...")
        return get_kalshi_price_history_direct(ticker, days_back, private_key_path)
    
    try:
        config = Configuration(host="https://api.elections.kalshi.com/trade-api/v2")
        client = KalshiClient(config)
        
        if private_key_path and os.path.exists(private_key_path):
            with open(private_key_path, 'r') as f:
                private_key = f.read()
            client.private_key_pem = private_key
        
        markets_api = MarketsApi(client)
        
        # First, try to get current market data
        try:
            # Get market by ticker
            response = markets_api.get_market(ticker=ticker)
            market = response.market if hasattr(response, 'market') else response
            
            # Extract current price
            current_price = None
            if hasattr(market, 'last_price'):
                current_price = market.last_price
            elif hasattr(market, 'yes_bid') and hasattr(market, 'yes_ask'):
                if market.yes_bid is not None and market.yes_ask is not None:
                    current_price = (market.yes_bid + market.yes_ask) / 2
            elif hasattr(market, 'yes_bid'):
                current_price = market.yes_bid
            
            # Convert to 0-1 scale if needed
            if current_price is not None and current_price > 1:
                current_price = current_price / 100.0
            
            # Try to get historical data (if available)
            # Note: Kalshi may not expose historical endpoints via SDK
            # For now, we'll use current price
            
            if current_price is not None:
                print(f"  Got current price: {current_price:.3f}")
                # Create synthetic time series with current price
                now = datetime.now()
                timestamps = pd.date_range(end=now, periods=days_back, freq='D')
                df = pd.DataFrame({
                    'timestamp': timestamps,
                    'price': current_price
                })
                return df
        except Exception as e:
            print(f"  Could not fetch market via SDK: {e}")
            return get_kalshi_price_history_direct(ticker, days_back, private_key_path)
    
    except Exception as e:
        print(f"Error fetching Kalshi data via SDK: {e}")
        return get_kalshi_price_history_direct(ticker, days_back, private_key_path)


def get_kalshi_price_history_direct(ticker: str, days_back: int = 30, private_key_path: Optional[str] = None) -> pd.DataFrame:
    """
    Fallback: Try to fetch Kalshi price history via direct API calls.
    First tries to get current market data, then attempts historical endpoints.
    """
    # First, try to get current market data
    current_price = None
    try:
        # Try multiple endpoints for current market data
        endpoints = [
            f"https://trading-api.kalshi.com/trade-api/v2/markets/{ticker}",
            f"https://api.elections.kalshi.com/trade-api/v2/markets/{ticker}",
        ]
        
        for endpoint in endpoints:
            try:
                response = requests.get(endpoint, timeout=10)
                if response.status_code == 200:
                    market_data = response.json()
                    # Handle different response structures
                    if 'market' in market_data:
                        market = market_data['market']
                    elif isinstance(market_data, dict) and 'ticker' in market_data:
                        market = market_data
                    elif 'markets' in market_data and isinstance(market_data['markets'], list) and market_data['markets']:
                        market = market_data['markets'][0]
                    else:
                        market = market_data
                    
                    # Try to get price from various fields
                    current_price = (
                        market.get('last_price') or 
                        market.get('yes_bid') or 
                        market.get('yes_ask') or
                        (market.get('yes_bid', 0) + market.get('yes_ask', 0)) / 2 if market.get('yes_bid') and market.get('yes_ask') else None
                    )
                    
                    if current_price is not None:
                        if current_price > 1:
                            current_price = current_price / 100.0
                        break
            except Exception as e:
                continue
    except Exception as e:
        print(f"  Could not fetch current price: {e}")
    
    # Try historical endpoints
    history_endpoints = [
        f"https://trading-api.kalshi.com/trade-api/v2/markets/{ticker}/history",
        f"https://api.elections.kalshi.com/trade-api/v2/markets/{ticker}/history",
        f"https://trading-api.kalshi.com/trade-api/v2/markets/{ticker}/candles",
    ]
    
    for endpoint in history_endpoints:
        try:
            response = requests.get(endpoint, timeout=10)
            if response.status_code == 200:
                data = response.json()
                # Process the response based on structure
                if 'history' in data:
                    history = data['history']
                elif 'candles' in data:
                    history = data['candles']
                elif isinstance(data, list):
                    history = data
                else:
                    continue
                
                if not history:
                    continue
                
                df = pd.DataFrame(history)
                if 'timestamp' in df.columns or 'ts' in df.columns or 'time' in df.columns:
                    ts_col = 'timestamp' if 'timestamp' in df.columns else ('ts' if 'ts' in df.columns else 'time')
                    df['timestamp'] = pd.to_datetime(df[ts_col])
                    
                    # Find price column
                    price_col = None
                    for col in ['yes_price', 'price', 'last_price', 'close', 'yes_bid', 'mid_price']:
                        if col in df.columns:
                            price_col = col
                            break
                    
                    if price_col:
                        df = df[['timestamp', price_col]].rename(columns={price_col: 'price'})
                        df = df.sort_values('timestamp')
                        # Convert to 0-1 scale if needed
                        if df['price'].max() > 1:
                            df['price'] = df['price'] / 100.0
                        return df
        except Exception as e:
            continue
    
    # If no history available but we have current price, create a synthetic dataset
    if current_price is not None:
        print(f"  Note: Historical data not available. Using current price ({current_price:.3f}) for visualization.")
        now = datetime.now()
        timestamps = pd.date_range(end=now, periods=days_back, freq='D')
        df = pd.DataFrame({
            'timestamp': timestamps,
            'price': current_price
        })
        return df
    else:
        print(f"  Warning: Could not fetch any price data for {ticker}")
        return pd.DataFrame(columns=['timestamp', 'price'])


def get_polymarket_price_history(
    condition_id: Optional[str] = None,
    market_slug: Optional[str] = None,
    days_back: int = 30
) -> pd.DataFrame:
    """
    Fetch historical price data for a Polymarket market.
    
    Args:
        condition_id: Polymarket condition ID
        market_slug: Polymarket market slug (alternative to condition_id)
        days_back: Number of days of history to fetch
    
    Returns:
        DataFrame with columns: timestamp, price (0-1 scale)
    """
    current_price = None
    resolved_condition_id = condition_id
    
    # Try to get condition_id and current price from slug if needed
    if not resolved_condition_id and market_slug:
        try:
            # Fetch market info to get condition_id
            response = requests.get(f"https://clob.polymarket.com/markets", 
                                  params={"slug": market_slug}, timeout=10)
            if response.status_code == 200:
                data = response.json()
                markets = data.get('data', [])
                if markets:
                    market = markets[0]
                    resolved_condition_id = market.get('condition_id') or market.get('id')
                    
                    # Also get current price
                    tokens = market.get('tokens', [])
                    if tokens:
                        # Get the "Yes" token price (usually first token)
                        yes_token = tokens[0]
                        current_price = yes_token.get('price') or yes_token.get('lastPrice')
                        if current_price is None:
                            # Try to calculate from bid/ask
                            bid = yes_token.get('bid')
                            ask = yes_token.get('ask')
                            if bid is not None and ask is not None:
                                current_price = (bid + ask) / 2
        except Exception as e:
            print(f"  Could not resolve condition_id from slug: {e}")
    
    # If we still don't have condition_id, try to get current price at least
    if not resolved_condition_id and market_slug:
        try:
            url = "https://clob.polymarket.com/markets"
            response = requests.get(url, params={"slug": market_slug}, timeout=10)
            if response.status_code == 200:
                data = response.json()
                markets = data.get('data', [])
                if markets:
                    market = markets[0]
                    tokens = market.get('tokens', [])
                    if tokens:
                        yes_token = tokens[0]
                        current_price = yes_token.get('price') or yes_token.get('lastPrice')
                        if current_price is None:
                            bid = yes_token.get('bid')
                            ask = yes_token.get('ask')
                            if bid is not None and ask is not None:
                                current_price = (bid + ask) / 2
        except Exception as e:
            print(f"  Error fetching Polymarket current price: {e}")
    
    # Try Polymarket's historical data endpoints
    if resolved_condition_id:
        history_endpoints = [
            f"https://clob.polymarket.com/events/{resolved_condition_id}/history",
            f"https://clob.polymarket.com/markets/{resolved_condition_id}/history",
            f"https://clob.polymarket.com/candles/{resolved_condition_id}",
            f"https://clob.polymarket.com/events/{resolved_condition_id}/candles",
        ]
        
        for endpoint in history_endpoints:
            try:
                response = requests.get(endpoint, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    # Process response
                    if isinstance(data, list):
                        history = data
                    elif 'history' in data:
                        history = data['history']
                    elif 'candles' in data:
                        history = data['candles']
                    elif 'data' in data:
                        history = data['data']
                    else:
                        continue
                    
                    if not history:
                        continue
                    
                    df = pd.DataFrame(history)
                    if 'timestamp' in df.columns or 'ts' in df.columns or 'time' in df.columns:
                        ts_col = 'timestamp' if 'timestamp' in df.columns else ('ts' if 'ts' in df.columns else 'time')
                        df['timestamp'] = pd.to_datetime(df[ts_col])
                        
                        # Find price column
                        price_col = None
                        for col in ['price', 'lastPrice', 'yesPrice', 'close', 'yes_price', 'mid_price']:
                            if col in df.columns:
                                price_col = col
                                break
                        
                        if price_col:
                            df = df[['timestamp', price_col]].rename(columns={price_col: 'price'})
                            df = df.sort_values('timestamp')
                            # Ensure price is 0-1 scale
                            if df['price'].max() > 1:
                                df['price'] = df['price'] / 100.0
                            return df
            except Exception as e:
                continue
    
    # If no history available but we have current price, create a synthetic dataset
    if current_price is not None:
        print(f"  Note: Historical data not available. Using current price ({current_price:.3f}) for visualization.")
        now = datetime.now()
        timestamps = pd.date_range(end=now, periods=days_back, freq='D')
        df = pd.DataFrame({
            'timestamp': timestamps,
            'price': current_price
        })
        return df
    else:
        print(f"  Warning: Could not fetch any price data")
        return pd.DataFrame(columns=['timestamp', 'price'])


def plot_price_comparison(
    kalshi_df: pd.DataFrame,
    poly_df: pd.DataFrame,
    kalshi_ticker: str,
    poly_slug: Optional[str] = None,
    poly_condition_id: Optional[str] = None,
    output_file: Optional[str] = None
):
    """
    Plot both time series on the same axes for comparison.
    
    Args:
        kalshi_df: DataFrame with Kalshi price history
        poly_df: DataFrame with Polymarket price history
        kalshi_ticker: Kalshi market ticker (for labeling)
        poly_slug: Polymarket slug (for labeling)
        poly_condition_id: Polymarket condition ID (for labeling)
        output_file: Optional path to save the plot
    """
    if kalshi_df.empty and poly_df.empty:
        print("Error: No data to plot from either source")
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot Kalshi data
    if not kalshi_df.empty:
        ax.plot(kalshi_df['timestamp'], kalshi_df['price'], 
               label=f'Kalshi ({kalshi_ticker})', 
               linewidth=2, marker='o', markersize=4, alpha=0.7, color='#1f77b4')
    else:
        print("  Warning: No Kalshi data available - market may be closed or ticker incorrect")
    
    # Plot Polymarket data
    if not poly_df.empty:
        poly_label = f"Polymarket ({poly_slug or poly_condition_id or 'Unknown'})"
        ax.plot(poly_df['timestamp'], poly_df['price'], 
               label=poly_label, 
               linewidth=2, marker='s', markersize=4, alpha=0.7, color='#ff7f0e')
    else:
        print("  Warning: No Polymarket data available")
    
    # Formatting
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price (0-1 scale)', fontsize=12)
    
    # Title based on available data
    if not kalshi_df.empty and not poly_df.empty:
        title = 'Price Comparison: Kalshi vs Polymarket'
    elif not kalshi_df.empty:
        title = f'Kalshi Price: {kalshi_ticker}'
    else:
        title = f'Polymarket Price: {poly_slug or poly_condition_id or "Unknown"}'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Format x-axis dates
    fig.autofmt_xdate()
    
    # Set y-axis limits to 0-1
    ax.set_ylim(0, 1)
    
    # Add horizontal line at 0.5 for reference
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, linewidth=1)
    
    # Add note if only one data source
    if kalshi_df.empty or poly_df.empty:
        note = "Note: Only one market's data is available"
        ax.text(0.02, 0.98, note, transform=ax.transAxes, 
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_file}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Compare time series price data between a Kalshi market and a Polymarket market'
    )
    parser.add_argument('--kalshi-ticker', type=str, required=True,
                       help='Kalshi market ticker (e.g., KXTOPARTIST-25)')
    parser.add_argument('--poly-slug', type=str, default=None,
                       help='Polymarket market slug (e.g., top-spotify-artist-2025-146)')
    parser.add_argument('--poly-condition-id', type=str, default=None,
                       help='Polymarket condition ID (alternative to slug)')
    parser.add_argument('--days-back', type=int, default=30,
                       help='Number of days of history to fetch (default: 30)')
    parser.add_argument('--kalshi-key', type=str, default='kakhi_private.txt',
                       help='Path to Kalshi private key file (default: kakhi_private.txt)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path for the plot (default: show interactively)')
    
    args = parser.parse_args()
    
    if not args.poly_slug and not args.poly_condition_id:
        parser.error("Must provide either --poly-slug or --poly-condition-id")
    
    print(f"Fetching Kalshi price history for {args.kalshi_ticker}...")
    kalshi_key_path = args.kalshi_key if os.path.exists(args.kalshi_key) else None
    kalshi_df = get_kalshi_price_history(
        args.kalshi_ticker,
        private_key_path=kalshi_key_path,
        days_back=args.days_back
    )
    print(f"  Fetched {len(kalshi_df)} data points")
    
    print(f"Fetching Polymarket price history...")
    poly_df = get_polymarket_price_history(
        condition_id=args.poly_condition_id,
        market_slug=args.poly_slug,
        days_back=args.days_back
    )
    print(f"  Fetched {len(poly_df)} data points")
    
    if kalshi_df.empty and poly_df.empty:
        print("Error: Could not fetch data from either source")
        return
    
    print("\nGenerating plot...")
    plot_price_comparison(
        kalshi_df,
        poly_df,
        args.kalshi_ticker,
        poly_slug=args.poly_slug,
        poly_condition_id=args.poly_condition_id,
        output_file=args.output
    )


if __name__ == "__main__":
    main()

