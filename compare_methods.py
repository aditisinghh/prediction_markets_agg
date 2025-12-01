"""
Compare results from different matching methods.
"""

import json
from typing import Dict, List
from collections import defaultdict


def load_matches(file_path: str) -> Dict:
    """Load matches from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compare_methods(
    text_based_file: str = "market_matches_text_based.json",
    semantic_file: str = "market_matches_semantic.json",
    hybrid_file: str = "market_matches_hybrid.json"
):
    """
    Compare results from all three matching methods.
    """
    print("=" * 100)
    print("COMPARING MATCHING METHODS")
    print("=" * 100)
    
    # Load matches
    text_matches_data = load_matches(text_based_file)
    semantic_matches_data = load_matches(semantic_file)
    hybrid_matches_data = load_matches(hybrid_file)
    
    text_matches = text_matches_data.get("matches", [])
    semantic_matches = semantic_matches_data.get("matches", [])
    hybrid_matches = hybrid_matches_data.get("matches", [])
    
    print(f"\nMethod 1 (Text-Based): {len(text_matches)} matches")
    print(f"Method 2 (Semantic): {len(semantic_matches)} matches")
    print(f"Method 3 (Hybrid): {len(hybrid_matches)} matches")
    
    # Create sets of matched pairs for comparison
    text_pairs = set()
    for match in text_matches:
        pair = (
            match.get("kalshi_ticker"),
            match.get("polymarket_slug")
        )
        text_pairs.add(pair)
    
    semantic_pairs = set()
    for match in semantic_matches:
        pair = (
            match.get("kalshi_ticker"),
            match.get("polymarket_slug")
        )
        semantic_pairs.add(pair)
    
    hybrid_pairs = set()
    for match in hybrid_matches:
        pair = (
            match.get("kalshi_ticker"),
            match.get("polymarket_slug")
        )
        hybrid_pairs.add(pair)
    
    # Find overlaps
    all_three = text_pairs & semantic_pairs & hybrid_pairs
    text_semantic = (text_pairs & semantic_pairs) - hybrid_pairs
    text_hybrid = (text_pairs & hybrid_pairs) - semantic_pairs
    semantic_hybrid = (semantic_pairs & hybrid_pairs) - text_pairs
    text_only = text_pairs - semantic_pairs - hybrid_pairs
    semantic_only = semantic_pairs - text_pairs - hybrid_pairs
    hybrid_only = hybrid_pairs - text_pairs - semantic_pairs
    
    print(f"\nMatches found by all three methods: {len(all_three)}")
    print(f"Text + Semantic (not hybrid): {len(text_semantic)}")
    print(f"Text + Hybrid (not semantic): {len(text_hybrid)}")
    print(f"Semantic + Hybrid (not text): {len(semantic_hybrid)}")
    print(f"Text-based only: {len(text_only)}")
    print(f"Semantic only: {len(semantic_only)}")
    print(f"Hybrid only: {len(hybrid_only)}")
    
    # Show matches found by all three methods
    if all_three:
        print("\n" + "=" * 100)
        print("MATCHES FOUND BY ALL THREE METHODS:")
        print("=" * 100)
        
        for pair in list(all_three)[:10]:
            kalshi_ticker, poly_slug = pair
            
            text_match = next(
                (m for m in text_matches if m.get("kalshi_ticker") == kalshi_ticker and m.get("polymarket_slug") == poly_slug),
                None
            )
            semantic_match = next(
                (m for m in semantic_matches if m.get("kalshi_ticker") == kalshi_ticker and m.get("polymarket_slug") == poly_slug),
                None
            )
            hybrid_match = next(
                (m for m in hybrid_matches if m.get("kalshi_ticker") == kalshi_ticker and m.get("polymarket_slug") == poly_slug),
                None
            )
            
            if text_match and semantic_match and hybrid_match:
                print(f"\nKalshi: {text_match.get('kalshi_title', '')[:70]}")
                print(f"Poly: {text_match.get('polymarket_question', '')[:70]}")
                print(f"  Text-based score: {text_match.get('overall_score', 0):.3f}")
                print(f"  Semantic score: {semantic_match.get('overall_score', 0):.3f}")
                print(f"  Hybrid score: {hybrid_match.get('overall_score', 0):.3f}")
    
    # Show semantic-only matches
    if semantic_only:
        print("\n" + "=" * 100)
        print("SEMANTIC-ONLY MATCHES (Found only by semantic similarity):")
        print("=" * 100)
        
        for pair in list(semantic_only)[:10]:
            kalshi_ticker, poly_slug = pair
            match = next(
                (m for m in semantic_matches if m.get("kalshi_ticker") == kalshi_ticker and m.get("polymarket_slug") == poly_slug),
                None
            )
            if match:
                print(f"\nScore: {match.get('overall_score', 0):.3f}")
                print(f"  Kalshi: {match.get('kalshi_title', '')[:70]}")
                print(f"  Poly: {match.get('polymarket_question', '')[:70]}")
    
    # Show text-only matches
    if text_only:
        print("\n" + "=" * 100)
        print("TEXT-ONLY MATCHES (Found only by text-based methods):")
        print("=" * 100)
        
        for pair in list(text_only)[:10]:
            kalshi_ticker, poly_slug = pair
            match = next(
                (m for m in text_matches if m.get("kalshi_ticker") == kalshi_ticker and m.get("polymarket_slug") == poly_slug),
                None
            )
            if match:
                print(f"\nScore: {match.get('overall_score', 0):.3f} ({match.get('match_method', 'unknown')})")
                print(f"  Kalshi: {match.get('kalshi_title', '')[:70]}")
                print(f"  Poly: {match.get('polymarket_question', '')[:70]}")
    
    # Show hybrid-only matches
    if hybrid_only:
        print("\n" + "=" * 100)
        print("HYBRID-ONLY MATCHES (Found only by hybrid method):")
        print("=" * 100)
        
        for pair in list(hybrid_only)[:10]:
            kalshi_ticker, poly_slug = pair
            match = next(
                (m for m in hybrid_matches if m.get("kalshi_ticker") == kalshi_ticker and m.get("polymarket_slug") == poly_slug),
                None
            )
            if match:
                scores = match.get('scores', {})
                print(f"\nScore: {match.get('overall_score', 0):.3f}")
                print(f"  Kalshi: {match.get('kalshi_title', '')[:70]}")
                print(f"  Poly: {match.get('polymarket_question', '')[:70]}")
                print(f"  Breakdown - Text: {scores.get('text', 0):.3f}, "
                      f"Semantic: {scores.get('semantic', 0):.3f}, "
                      f"Date: {scores.get('date', 0):.3f}")
    
    # Statistics
    print("\n" + "=" * 100)
    print("STATISTICS")
    print("=" * 100)
    
    if text_matches:
        text_scores = [m.get("overall_score", 0) for m in text_matches]
        print(f"\nText-Based Method:")
        print(f"  Average score: {sum(text_scores) / len(text_scores):.3f}")
        print(f"  Min score: {min(text_scores):.3f}")
        print(f"  Max score: {max(text_scores):.3f}")
        
        # Method breakdown
        method_counts = defaultdict(int)
        for m in text_matches:
            method_counts[m.get("match_method", "unknown")] += 1
        print(f"  Method breakdown: {dict(method_counts)}")
    
    if semantic_matches:
        semantic_scores = [m.get("overall_score", 0) for m in semantic_matches]
        print(f"\nSemantic Method:")
        print(f"  Average score: {sum(semantic_scores) / len(semantic_scores):.3f}")
        print(f"  Min score: {min(semantic_scores):.3f}")
        print(f"  Max score: {max(semantic_scores):.3f}")
    
    if hybrid_matches:
        hybrid_scores = [m.get("overall_score", 0) for m in hybrid_matches]
        print(f"\nHybrid Method:")
        print(f"  Average score: {sum(hybrid_scores) / len(hybrid_scores):.3f}")
        print(f"  Min score: {min(hybrid_scores):.3f}")
        print(f"  Max score: {max(hybrid_scores):.3f}")
        
        # Score component averages
        if hybrid_matches:
            avg_text = sum(m.get('scores', {}).get('text', 0) for m in hybrid_matches) / len(hybrid_matches)
            avg_semantic = sum(m.get('scores', {}).get('semantic', 0) for m in hybrid_matches) / len(hybrid_matches)
            avg_date = sum(m.get('scores', {}).get('date', 0) for m in hybrid_matches) / len(hybrid_matches)
            print(f"  Component averages - Text: {avg_text:.3f}, Semantic: {avg_semantic:.3f}, Date: {avg_date:.3f}")


if __name__ == "__main__":
    compare_methods()

