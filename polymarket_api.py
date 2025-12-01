"""
Polymarket API integration for fetching active prediction markets.
"""

from typing import List, Dict, Optional
import requests
import json
from datetime import datetime


POLYMARKET_API_URL = "https://clob.polymarket.com/markets"


def get_polymarket_active_markets(
    limit: Optional[int] = None,
    active: Optional[bool] = True,
    closed: Optional[bool] = None,
    cursor: Optional[str] = None,
    accepting_only: bool = True
) -> Dict:
    """
    Query the Polymarket API to get active prediction markets and relevant information.
    
    Args:
        limit: Maximum number of markets to return (optional, default: 100)
        active: Whether to include active markets (default: True)
        closed: Whether to include closed markets (optional, None means no filter)
        cursor: Pagination cursor for retrieving more results (optional)
    
    Returns:
        Dictionary containing:
            - markets: List of market dictionaries with relevant information
            - cursor: Pagination cursor for next page (if available)
            - total_count: Total number of markets matching the query
    
    Each market dictionary includes all available fields from Polymarket API.
    """
    try:
        url = POLYMARKET_API_URL
        
        params = {}
        if limit:
            params["limit"] = limit
        if cursor:
            params["cursor"] = cursor
        
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Extract markets from response
        markets_data = data.get("data", [])
        
        # Filter by active/closed status if specified
        if active is not None:
            filtered_markets = []
            for market in markets_data:
                accepting_orders = market.get("accepting_orders", False)

                if accepting_only:
                    # Apply active filter based on accepting_orders flag
                    if active is True:
                        if not accepting_orders:
                            continue
                    elif active is False:
                        if accepting_orders:
                            continue
                else:
                    # Use Polymarket's active flag if available
                    market_active_flag = market.get("active")
                    if market_active_flag is not None and market_active_flag != active:
                        continue

                # Apply closed filter if explicitly set
                if closed is not None:
                    market_closed = market.get("closed", False)
                    if market_closed != closed:
                        continue

                filtered_markets.append(market)
            markets_data = filtered_markets
        elif closed is not None:
            # Only filter by closed if active is not specified
            filtered_markets = []
            for market in markets_data:
                market_closed = market.get("closed", False)
                if market_closed != closed:
                    continue
                filtered_markets.append(market)
            markets_data = filtered_markets
        
        # Extract and format market information
        markets = []
        for market in markets_data:
            # Preserve all fields from Polymarket's response
            market_info = dict(market) if isinstance(market, dict) else {}
            markets.append(market_info)
        
        return {
            "markets": markets,
            "cursor": data.get("next_cursor"),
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
    except Exception as e:
        return {
            "markets": [],
            "cursor": None,
            "total_count": 0,
            "error": str(e),
            "raw_response": None
        }


def get_polymarket_markets_by_query(
    search_query: Optional[str] = None,
    limit: Optional[int] = None
) -> Dict:
    """
    Query Polymarket markets with search query.
    
    Note: The API may not support direct text search, so this filters client-side.
    
    Args:
        search_query: Search query string to filter markets (optional)
        limit: Maximum number of markets to return (optional)
    
    Returns:
        Dictionary containing markets and metadata
    """
    try:
        # Fetch markets first
        result = get_polymarket_active_markets(
            limit=limit or 500,
            active=True,
            closed=None
        )
        
        if "error" in result:
            return result
        
        markets = result["markets"]
        
        # Filter by search query if provided
        if search_query:
            search_lower = search_query.lower()
            markets = [
                m for m in markets
                if search_lower in m.get("question", "").lower() or
                   search_lower in m.get("market_slug", "").lower() or
                   search_lower in m.get("description", "").lower()
            ]
        
        return {
            "markets": markets,
            "total_count": len(markets),
            "raw_response": result.get("raw_response")
        }
    
    except Exception as e:
        return {
            "markets": [],
            "total_count": 0,
            "error": str(e),
            "raw_response": None
        }


def get_all_polymarket_active_markets(
    limit_per_page: int = 1000,  # Increased default to fetch more per page
    active_only: bool = False,
    max_pages: Optional[int] = None  # None = fetch all pages
) -> List[Dict]:
    """
    Get all markets from Polymarket by paginating through all results.
    
    Args:
        limit_per_page: Number of markets per page (default: 100)
        active_only: If True, only return markets with accepting_orders=True
        max_pages: Maximum number of pages to fetch (None = all)
    
    Returns:
        List of all market dictionaries
    """
    all_markets = []
    cursor = None
    page_count = 0
    
    try:
        from tqdm import tqdm
        use_progress = True
    except ImportError:
        use_progress = False
    
    while True:
        if max_pages and page_count >= max_pages:
            print(f"Reached max pages limit ({max_pages}).")
            break
        
        result = get_polymarket_active_markets(
            limit=limit_per_page,
            active=None,
            closed=None,
            cursor=cursor,
            accepting_only=False  # Don't filter by accepting_orders when fetching all
        )
        
        if "error" in result:
            print(f"Error fetching markets: {result['error']}")
            break
        
        if not result["markets"]:
            break
        
        # Store original count before filtering
        original_count = len(result["markets"])
        
        # Filter for active markets if requested
        if active_only:
            result["markets"] = [m for m in result["markets"] if m.get("accepting_orders", False)]
        
        all_markets.extend(result["markets"])
        page_count += 1
        
        if use_progress:
            print(f"  Page {page_count}: Fetched {len(result['markets'])} markets (from {original_count} raw, total: {len(all_markets)})", end='\r')
        else:
            print(f"  Page {page_count}: Fetched {len(result['markets'])} markets (from {original_count} raw, total: {len(all_markets)})")
        
        # Check if we should continue based on original (unfiltered) count and cursor
        # If no cursor or we got fewer raw markets than requested, we've reached the end
        if not result.get("cursor") or original_count < limit_per_page:
            break
        
        cursor = result["cursor"]
    
    if use_progress:
        print()  # New line after progress
    
    return all_markets


if __name__ == "__main__":
    # Example usage - fetch a large dataset for matching
    print("Fetching Polymarket markets (multiple pages)...")

    all_markets = get_all_polymarket_active_markets(
        limit_per_page=500,
        active=None,            # Fetch all markets regardless of status
        closed=None,
        accepting_only=False,   # Include markets even if not currently accepting orders
        max_pages=20            # Safety limit
    )

    total_count = len(all_markets)

    print(f"\nFetched {total_count} markets from Polymarket")

    if total_count == 0:
        exit(0)

    # Save to JSON file
    output_file_json = "polymarket_markets.json"
    save_data = {
        "timestamp": datetime.now().isoformat(),
        "total_count": total_count,
        "markets": all_markets
    }

    with open(output_file_json, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    print(f"Saved {total_count} markets to {output_file_json}")

    # Also save a human-readable text file
    output_file_txt = "polymarket_markets.txt"
    with open(output_file_txt, 'w', encoding='utf-8') as f:
        f.write(f"Polymarket Markets (All Statuses) - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Markets: {total_count}\n")
        f.write("=" * 80 + "\n\n")

        for i, market in enumerate(all_markets, 1):
            f.write(f"{i}. {market.get('question', 'N/A')}\n")

            if market.get('market_slug'):
                f.write(f"   Slug: {market.get('market_slug')}\n")
            if market.get('condition_id'):
                f.write(f"   Condition ID: {market.get('condition_id')}\n")
            if market.get('question_id'):
                f.write(f"   Question ID: {market.get('question_id')}\n")
            if market.get('active') is not None:
                f.write(f"   Active: {market.get('active')}\n")
            if market.get('closed') is not None:
                f.write(f"   Closed: {market.get('closed')}\n")
            if market.get('accepting_orders') is not None:
                f.write(f"   Accepting Orders: {market.get('accepting_orders')}\n")
            if market.get('end_date_iso'):
                f.write(f"   End Date: {market.get('end_date_iso')}\n")
            if market.get('tokens'):
                f.write(f"   Tokens/Outcomes:\n")
                for token in market.get('tokens', []):
                    f.write(f"     - {token.get('outcome', 'N/A')}: Price {token.get('price', 'N/A')}\n")
            if market.get('description'):
                desc = market.get('description', '')[:200]
                f.write(f"   Description: {desc}...\n" if len(market.get('description', '')) > 200 else f"   Description: {desc}\n")

            f.write("\n" + "-" * 80 + "\n\n")

    print(f"Saved human-readable format to {output_file_txt}")

    # Print summary to console
    print("\nFirst few markets:")
    for i, market in enumerate(all_markets[:5], 1):
        print(f"\n{i}. {market.get('question', 'N/A')}")
        if market.get('market_slug'):
            print(f"   Slug: {market.get('market_slug')}")
        if market.get('active') is not None:
            print(f"   Active: {market.get('active')}")
        if market.get('accepting_orders') is not None:
            print(f"   Accepting Orders: {market.get('accepting_orders')}")
        if market.get('tokens'):
            print(f"   Outcomes: {', '.join([t.get('outcome', '') for t in market.get('tokens', [])])}")
