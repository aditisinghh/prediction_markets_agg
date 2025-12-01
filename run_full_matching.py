#!/usr/bin/env python3
"""
End-to-end script to fetch active markets from Kalshi and Polymarket,
then run all matching methods and compare results.

You basically, set your N yes shares to be (Num no * (P no) / (1 - pYes)

"""

import os
import sys
import json
from datetime import datetime
from typing import Optional
from tqdm import tqdm

# Import our modules
from kalshi_api import get_all_kalshi_active_markets
from polymarket_api import get_all_polymarket_active_markets
from market_matcher import (
    text_based_matching,
    semantic_similarity_matching,
    hybrid_multi_stage_matching,
    save_matches,
    save_matches_txt,
    print_matches_summary
)
from compare_methods import compare_methods


def fetch_active_markets(
    kalshi_private_key: Optional[str] = None,
    max_kalshi: Optional[int] = None,
    max_polymarket: Optional[int] = None,
    active_only: bool = True,
    force_refetch: bool = False,
    use_cache: bool = True
):
    """
    Fetch active markets from both Kalshi and Polymarket.
    Uses cached data if available unless force_refetch is True.
    
    Args:
        kalshi_private_key: Path to Kalshi private key file
        max_kalshi: Maximum number of Kalshi markets to fetch (None = all)
        max_polymarket: Maximum number of Polymarket markets to fetch (None = all)
        active_only: If True, only fetch actively trading markets
        force_refetch: If True, ignore cache and re-fetch all data
        use_cache: If True, load from cache if available
    
    Returns:
        Tuple of (kalshi_markets, polymarket_markets)
    """
    print("\n" + "=" * 100)
    print("FETCHING ACTIVE MARKETS")
    print("=" * 100)
    
    kalshi_cache_file = "kalshi_markets.json"
    poly_cache_file = "polymarket_markets.json"
    
    # Check for cached data
    kalshi_markets = []
    polymarket_markets = []
    
    if use_cache and not force_refetch:
        # Try to load Kalshi from cache
        if os.path.exists(kalshi_cache_file):
            try:
                with open(kalshi_cache_file, 'r', encoding='utf-8') as f:
                    kalshi_data = json.load(f)
                    cached_active_only = kalshi_data.get("active_only", None)
                    # Only use cache if it matches our filter
                    if cached_active_only == active_only or cached_active_only is None:
                        kalshi_markets = kalshi_data.get("markets", [])
                        if kalshi_markets:
                            print(f"\n[1/2] Loading Kalshi markets from cache...")
                            print(f"   Found {len(kalshi_markets)} markets in {kalshi_cache_file}")
                            if max_kalshi:
                                kalshi_markets = kalshi_markets[:max_kalshi]
                                print(f"   Using first {len(kalshi_markets)} (limit: {max_kalshi})")
            except Exception as e:
                print(f"   Warning: Could not load Kalshi cache: {e}")
                kalshi_markets = []
        
        # Try to load Polymarket from cache
        if os.path.exists(poly_cache_file):
            try:
                with open(poly_cache_file, 'r', encoding='utf-8') as f:
                    poly_data = json.load(f)
                    cached_active_only = poly_data.get("active_only", None)
                    # Only use cache if it matches our filter
                    if cached_active_only == active_only or cached_active_only is None:
                        polymarket_markets = poly_data.get("markets", [])
                        if polymarket_markets:
                            print(f"\n[2/2] Loading Polymarket markets from cache...")
                            print(f"   Found {len(polymarket_markets)} markets in {poly_cache_file}")
                            if max_polymarket:
                                polymarket_markets = polymarket_markets[:max_polymarket]
                                print(f"   Using first {len(polymarket_markets)} (limit: {max_polymarket})")
            except Exception as e:
                print(f"   Warning: Could not load Polymarket cache: {e}")
                polymarket_markets = []
    
    # Fetch Kalshi markets if not loaded from cache
    if not kalshi_markets:
        print("\n[1/2] Fetching Kalshi markets...")
        if active_only:
            print("   Filter: Active markets only (status='open')")
        else:
            print("   Filter: All markets")
        
        kalshi_private_key = kalshi_private_key or "kakhi_private.txt"
        
        if not os.path.exists(kalshi_private_key):
            print(f"   ERROR: Kalshi private key not found at {kalshi_private_key}")
            print("   Skipping Kalshi fetch...")
            kalshi_markets = []
        else:
            try:
                all_kalshi = get_all_kalshi_active_markets(
                    status="open" if active_only else "all",
                    private_key_path=kalshi_private_key
                )
                
                if max_kalshi:
                    kalshi_markets = all_kalshi[:max_kalshi]
                    print(f"   Fetched {len(all_kalshi)} total, using first {len(kalshi_markets)}")
                else:
                    kalshi_markets = all_kalshi
                    print(f"   Fetched ALL {len(kalshi_markets)} active markets")
                
                # Show progress while fetching
                if len(all_kalshi) > 100:
                    print(f"   Progress: Fetched {len(kalshi_markets)} markets...")
                
                # Save Kalshi markets
                kalshi_output = {
                    "timestamp": datetime.now().isoformat(),
                    "total_count": len(kalshi_markets),
                    "active_only": active_only,
                    "markets": kalshi_markets
                }
                with open(kalshi_cache_file, 'w', encoding='utf-8') as f:
                    json.dump(kalshi_output, f, indent=2, ensure_ascii=False, default=str)
                print(f"   Saved to {kalshi_cache_file}")
                
            except Exception as e:
                print(f"   ERROR fetching Kalshi markets: {e}")
                kalshi_markets = []
    
    # Fetch Polymarket markets if not loaded from cache
    if not polymarket_markets:
        print("\n[2/2] Fetching Polymarket markets...")
        if active_only:
            print("   Filter: Active markets only (accepting_orders=True)")
        else:
            print("   Filter: All markets")
        
        try:
            all_poly = get_all_polymarket_active_markets(
                limit_per_page=1000,  # Increased for faster fetching
                active_only=active_only,
                max_pages=None  # Fetch all pages - no limit
            )
            
            if max_polymarket:
                polymarket_markets = all_poly[:max_polymarket]
                print(f"   Fetched {len(all_poly)} total, using first {len(polymarket_markets)}")
            else:
                polymarket_markets = all_poly
                print(f"   Fetched ALL {len(polymarket_markets)} active markets")
            
            # Show progress while fetching
            if len(all_poly) > 100:
                print(f"   Progress: Fetched {len(polymarket_markets)} markets...")
            
            # Save Polymarket markets
            poly_output = {
                "timestamp": datetime.now().isoformat(),
                "total_count": len(polymarket_markets),
                "active_only": active_only,
                "markets": polymarket_markets
            }
            with open(poly_cache_file, 'w', encoding='utf-8') as f:
                json.dump(poly_output, f, indent=2, ensure_ascii=False, default=str)
            print(f"   Saved to {poly_cache_file}")
            
        except Exception as e:
            print(f"   ERROR fetching Polymarket markets: {e}")
            polymarket_markets = []
    
    print(f"\n✓ Total markets loaded: {len(kalshi_markets)} Kalshi + {len(polymarket_markets)} Polymarket")
    if use_cache and (kalshi_markets or polymarket_markets):
        print("   (Some or all markets loaded from cache - use --force-refetch to re-fetch)")
    
    return kalshi_markets, polymarket_markets


def run_all_matching_methods(
    kalshi_markets,
    polymarket_markets,
    run_text: bool = True,
    run_semantic: bool = True,
    run_hybrid: bool = True
):
    """
    Run all matching methods on the provided markets.
    
    Args:
        kalshi_markets: List of Kalshi market dictionaries
        polymarket_markets: List of Polymarket market dictionaries
        run_text: Whether to run text-based matching
        run_semantic: Whether to run semantic similarity matching
        run_hybrid: Whether to run hybrid multi-stage matching
    
    Returns:
        Dictionary with results from each method
    """
    print("\n" + "=" * 100)
    print("RUNNING MATCHING METHODS")
    print("=" * 100)
    
    results = {}
    
    # Method 1: Text-based matching
    if run_text:
        print("\n[1/3] Text-Based Matching...")
        try:
            matches_text = text_based_matching(
                kalshi_markets,
                polymarket_markets,
                fuzzy_threshold=0.65,  # Lowered from 0.7
                token_threshold=0.45,  # Lowered from 0.5
                substring_threshold=0.55,  # Lowered from 0.6
                filter_by_years=True,
                max_year_diff=1
            )
            print_matches_summary(matches_text, limit=10, method="text_based")
            save_matches(matches_text, "market_matches_text_based.json", "text_based")
            save_matches_txt(matches_text, "market_matches_text_based.txt", "text_based")
            results['text'] = matches_text
            print(f"   ✓ Found {len(matches_text)} matches")
        except Exception as e:
            print(f"   ✗ Error: {e}")
            results['text'] = []
    
    # Method 2: Semantic similarity matching
    if run_semantic:
        print("\n[2/3] Semantic Similarity Matching...")
        try:
            matches_semantic = semantic_similarity_matching(
                kalshi_markets,
                polymarket_markets,
                similarity_threshold=0.65,  # Lowered from 0.7
                model_name="all-MiniLM-L6-v2",
                filter_by_years=True,
                max_year_diff=1
            )
            print_matches_summary(matches_semantic, limit=10, method="semantic")
            save_matches(matches_semantic, "market_matches_semantic.json", "semantic")
            save_matches_txt(matches_semantic, "market_matches_semantic.txt", "semantic")
            results['semantic'] = matches_semantic
            print(f"   ✓ Found {len(matches_semantic)} matches")
        except Exception as e:
            print(f"   ✗ Error: {e}")
            results['semantic'] = []
    
    # Method 3: Hybrid multi-stage matching
    if run_hybrid:
        print("\n[3/3] Hybrid Multi-Stage Matching...")
        try:
            matches_hybrid = hybrid_multi_stage_matching(
                kalshi_markets,
                polymarket_markets,
                fuzzy_threshold=0.55,  # Lowered from 0.6
                token_threshold=0.35,  # Lowered from 0.4
                substring_threshold=0.45,  # Lowered from 0.5
                semantic_threshold=0.55,  # Lowered from 0.6
                use_semantic=True,
                date_filter_enabled=False,  # Disabled - too strict, dates might not align
                max_days_diff=60,  # Increased if enabled
                filter_by_years=True,
                max_year_diff=1,
                weight_text=0.35,  # Adjusted weights
                weight_semantic=0.4,  # Increased semantic weight
                weight_date=0.1,  # Reduced date weight
                weight_category=0.1,
                weight_outcome=0.05,
                overall_threshold=0.55  # Lowered from 0.65
            )
            print_matches_summary(matches_hybrid, limit=10, method="hybrid")
            save_matches(matches_hybrid, "market_matches_hybrid.json", "hybrid")
            save_matches_txt(matches_hybrid, "market_matches_hybrid.txt", "hybrid")
            results['hybrid'] = matches_hybrid
            print(f"   ✓ Found {len(matches_hybrid)} matches")
        except Exception as e:
            print(f"   ✗ Error: {e}")
            results['hybrid'] = []
    
    return results


def main():
    """
    Main function to run the full pipeline.
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Fetch active markets and run all matching methods",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fetch all active markets and run all methods (uses cache if available)
  python run_full_matching.py --active-only
  
  # Force re-fetch all markets (ignore cache)
  python run_full_matching.py --active-only --force-refetch
  
  # Run matching only on cached data (skip fetching)
  python run_full_matching.py --active-only --no-cache
  
  # Fetch limited markets (faster for testing)
  python run_full_matching.py --active-only --max-kalshi 1000 --max-poly 1000
  
  # Skip semantic matching (faster)
  python run_full_matching.py --active-only --no-semantic
        """
    )
    
    parser.add_argument(
        '--active-only',
        action='store_true',
        help='Only fetch actively trading markets (default: False)'
    )
    
    parser.add_argument(
        '--max-kalshi',
        type=int,
        default=None,
        help='Maximum number of Kalshi markets to fetch (default: all)'
    )
    
    parser.add_argument(
        '--max-poly',
        type=int,
        default=None,
        help='Maximum number of Polymarket markets to fetch (default: all)'
    )
    
    parser.add_argument(
        '--kalshi-key',
        type=str,
        default='kakhi_private.txt',
        help='Path to Kalshi private key file (default: kakhi_private.txt)'
    )
    
    parser.add_argument(
        '--force-refetch',
        action='store_true',
        help='Force re-fetch of all markets, ignoring cache'
    )
    
    parser.add_argument(
        '--no-cache',
        action='store_true',
        help='Do not use cached data (always fetch fresh)'
    )
    
    parser.add_argument(
        '--no-text',
        action='store_true',
        help='Skip text-based matching'
    )
    
    parser.add_argument(
        '--no-semantic',
        action='store_true',
        help='Skip semantic similarity matching'
    )
    
    parser.add_argument(
        '--no-hybrid',
        action='store_true',
        help='Skip hybrid multi-stage matching'
    )
    
    parser.add_argument(
        '--no-compare',
        action='store_true',
        help='Skip comparison of methods'
    )
    
    args = parser.parse_args()
    
    print("=" * 100)
    print("MARKET MATCHING PIPELINE")
    print("=" * 100)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Active-only mode: {args.active_only}")
    if args.max_kalshi:
        print(f"Max Kalshi markets: {args.max_kalshi}")
    if args.max_poly:
        print(f"Max Polymarket markets: {args.max_poly}")
    if args.force_refetch:
        print("Force re-fetch: True (ignoring cache)")
    if args.no_cache:
        print("Cache disabled: True (always fetch fresh)")
    
    # Step 1: Fetch markets
    # If no limits specified, fetch all markets
    max_kalshi = args.max_kalshi if args.max_kalshi else None
    max_poly = args.max_poly if args.max_poly else None
    
    kalshi_markets, polymarket_markets = fetch_active_markets(
        kalshi_private_key=args.kalshi_key,
        max_kalshi=max_kalshi,
        max_polymarket=max_poly,
        active_only=args.active_only,
        force_refetch=args.force_refetch,
        use_cache=not args.no_cache
    )
    
    if not kalshi_markets and not polymarket_markets:
        print("\nERROR: No markets loaded. Exiting.")
        sys.exit(1)
    
    # Step 2: Run matching methods
    results = run_all_matching_methods(
        kalshi_markets,
        polymarket_markets,
        run_text=not args.no_text,
        run_semantic=not args.no_semantic,
        run_hybrid=not args.no_hybrid
    )
    
    # Step 3: Compare methods
    if not args.no_compare:
        print("\n" + "=" * 100)
        print("COMPARING METHODS")
        print("=" * 100)
        compare_methods(
            text_based_file="market_matches_text_based.json",
            semantic_file="market_matches_semantic.json",
            hybrid_file="market_matches_hybrid.json"
        )
    
    # Final summary
    print("\n" + "=" * 100)
    print("PIPELINE COMPLETE")
    print("=" * 100)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults:")
    print(f"  Kalshi markets: {len(kalshi_markets)}")
    print(f"  Polymarket markets: {len(polymarket_markets)}")
    print(f"  Text-based matches: {len(results.get('text', []))}")
    print(f"  Semantic matches: {len(results.get('semantic', []))}")
    print(f"  Hybrid matches: {len(results.get('hybrid', []))}")
    
    print(f"\nOutput files:")
    print(f"  - kalshi_markets.json")
    print(f"  - polymarket_markets.json")
    print(f"  - market_matches_text_based.json")
    print(f"  - market_matches_text_based.txt")
    print(f"  - market_matches_semantic.json")
    print(f"  - market_matches_semantic.txt")
    print(f"  - market_matches_hybrid.json")
    print(f"  - market_matches_hybrid.txt")


if __name__ == "__main__":
    main()
