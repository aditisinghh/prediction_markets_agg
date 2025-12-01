# Market Matching Methods

This document describes the different matching strategies implemented for pairing Kalshi and Polymarket markets.

## Implementation Status

### ✅ Method 1: Text-Based Matching (COMPLETED)

**File:** `market_matcher.py`

**Approaches:**
1. **Exact Matching**: Normalized text comparison (case-insensitive, punctuation removed)
2. **Substring Matching**: Checks if one text contains the other
3. **Fuzzy String Matching**: Uses `rapidfuzz` library with multiple algorithms:
   - Ratio (standard edit distance)
   - Partial ratio (substring matching)
   - Token sort ratio (word order independent)
4. **Token-Based Matching**: Jaccard similarity on word sets

**Parameters:**
- `fuzzy_threshold`: 0.7 (70% similarity required)
- `token_threshold`: 0.5 (50% word overlap required)
- `substring_threshold`: 0.6 (60% coverage required)

**Output:**
- `market_matches_text_based.json`: JSON with all matches and scores
- `market_matches_text_based.txt`: Human-readable format

**Current Results:**
- 0 matches found in current sample (50 Kalshi + 13 Polymarket markets)
- This is expected as the sample markets don't overlap in topics
- The matching logic is working correctly (tested with lower thresholds)

### ✅ Method 2: Semantic Similarity (COMPLETED)

**File:** `market_matcher.py` - `semantic_similarity_matching()` function

**Approach:**
- Uses sentence transformers (`sentence-transformers` library)
- Embedding-based cosine similarity
- Model: `all-MiniLM-L6-v2` (lightweight, fast)
- Encodes all market texts into embeddings
- Computes pairwise cosine similarity
- Returns matches above threshold

**Parameters:**
- `similarity_threshold`: 0.7 (70% semantic similarity required)
- `model_name`: "all-MiniLM-L6-v2" (can use "all-mpnet-base-v2" for better quality)
- `batch_size`: 32 (for encoding)

**Output:**
- `market_matches_semantic.json`: JSON with all matches and scores
- `market_matches_semantic.txt`: Human-readable format

**Current Results:**
- 0 matches found in current sample (same as text-based)
- Successfully tested with lower thresholds - finding semantic similarities
- Can catch matches that text-based methods miss due to different wording

### ✅ Method 3: Hybrid Multi-Stage (COMPLETED)

**File:** `market_matcher.py` - `hybrid_multi_stage_matching()` function

**Multi-Stage Approach:**
1. **Date Overlap Filtering**: Filters markets by expiration/end date proximity (±30 days default)
2. **Text-Based Matching**: Uses all text matching methods from Method 1
3. **Semantic Similarity**: Uses embedding-based similarity from Method 2
4. **Category/Tag Matching**: Jaccard similarity on tags/categories
5. **Outcome Structure Matching**: Checks if both are binary markets
6. **Weighted Scoring**: Combines all scores with configurable weights

**Default Weights:**
- Text: 0.4 (40%)
- Semantic: 0.3 (30%)
- Date: 0.15 (15%)
- Category: 0.1 (10%)
- Outcome: 0.05 (5%)

**Parameters:**
- `overall_threshold`: 0.65 (65% weighted score required)
- `date_filter_enabled`: True (filters by date overlap first)
- `max_days_diff`: 30 (maximum days difference for date overlap)
- `use_semantic`: True (includes semantic similarity)

**Output:**
- `market_matches_hybrid.json`: JSON with all matches and detailed scores
- `market_matches_hybrid.txt`: Human-readable format with score breakdown

**Current Results:**
- 0 matches found in current sample (same as other methods)
- Most comprehensive approach, combining all signals
- Best for finding matches that might be missed by individual methods

## Usage

```python
from market_matcher import load_markets_from_files, text_based_matching

# Load markets
kalshi_markets, polymarket_markets = load_markets_from_files()

# Run text-based matching
matches = text_based_matching(
    kalshi_markets,
    polymarket_markets,
    fuzzy_threshold=0.7,
    token_threshold=0.5,
    substring_threshold=0.6
)

# Matches are sorted by overall_score (descending)
for match in matches:
    print(f"Score: {match['overall_score']:.3f}")
    print(f"Method: {match['match_method']}")
    print(f"Kalshi: {match['kalshi_title']}")
    print(f"Polymarket: {match['polymarket_question']}")
```

## Match Structure

Each match contains:
- `kalshi_ticker`: Kalshi market ticker
- `kalshi_title`: Kalshi market title
- `polymarket_slug`: Polymarket market slug
- `polymarket_question`: Polymarket question text
- `scores`: Dictionary with individual scores (exact, fuzzy, token, substring)
- `overall_score`: Combined score (0-1)
- `match_method`: Which method triggered the match
- `kalshi_market`: Full Kalshi market data
- `polymarket_market`: Full Polymarket market data

## Comparison Tool

**File:** `compare_methods.py`

Run to compare results from different methods:
```bash
python compare_methods.py
```

This will show:
- Number of matches from each method
- Common matches (found by both)
- Method-specific matches
- Score statistics

## Next Steps

1. ✅ Implement Method 2 (Semantic Similarity) - DONE
2. ✅ Implement Method 3 (Hybrid Multi-Stage) - DONE
3. Compare all three methods on a larger dataset
4. Evaluate precision/recall for each method
5. Create a unified matching interface

## Running All Methods

To run all three methods and compare results:

```bash
python market_matcher.py all
```

To run individual methods:
```bash
python market_matcher.py text      # Method 1
python market_matcher.py semantic  # Method 2
python market_matcher.py hybrid    # Method 3
```

To compare results:
```bash
python compare_methods.py
```

