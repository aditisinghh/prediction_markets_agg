"""
Market matching module for pairing Kalshi and Polymarket markets.
Implements multiple matching strategies for comparison.
"""

import json
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import re
from dateutil import parser as date_parser


def get_kalshi_url(ticker: Optional[str]) -> str:
    """
    Generate Kalshi market URL from ticker.
    Format: https://kalshi.com/markets/{ticker}
    """
    if not ticker:
        return ""
    # Convert ticker to lowercase and replace any special chars
    ticker_clean = ticker.lower().replace("_", "-")
    return f"https://kalshi.com/markets/{ticker_clean}"


def get_polymarket_url(slug: Optional[str], event_id: Optional[str] = None) -> str:
    """
    Generate Polymarket market URL from slug or event_id.
    Format: https://polymarket.com/event/{slug} or https://polymarket.com/event/{event_id}
    """
    if slug:
        return f"https://polymarket.com/event/{slug}"
    elif event_id:
        return f"https://polymarket.com/event/{event_id}"
    return ""


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison: lowercase, remove punctuation, trim whitespace.
    """
    if not text:
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation except spaces
    text = re.sub(r'[^\w\s]', ' ', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def exact_match(kalshi_title: str, polymarket_question: str) -> bool:
    """
    Check if texts match exactly after normalization.
    """
    kalshi_norm = normalize_text(kalshi_title)
    poly_norm = normalize_text(polymarket_question)
    return kalshi_norm == poly_norm


def substring_match(kalshi_title: str, polymarket_question: str) -> Tuple[bool, float]:
    """
    Check if one text is a substring of the other (after normalization).
    Returns (is_match, similarity_score).
    """
    kalshi_norm = normalize_text(kalshi_title)
    poly_norm = normalize_text(polymarket_question)
    
    if not kalshi_norm or not poly_norm:
        return False, 0.0
    
    # Check if one contains the other
    if kalshi_norm in poly_norm:
        # Calculate similarity as ratio of shorter to longer
        similarity = len(kalshi_norm) / len(poly_norm) if poly_norm else 0.0
        return True, similarity
    elif poly_norm in kalshi_norm:
        similarity = len(poly_norm) / len(kalshi_norm) if kalshi_norm else 0.0
        return True, similarity
    
    return False, 0.0


def fuzzy_match(kalshi_title: str, polymarket_question: str) -> float:
    """
    Calculate fuzzy string matching score using edit distance.
    Uses rapidfuzz if available, falls back to difflib.
    Returns similarity score between 0 and 1.
    """
    try:
        from rapidfuzz import fuzz
        # Use ratio which returns 0-100, convert to 0-1
        ratio = fuzz.ratio(kalshi_title, polymarket_question) / 100.0
        # Also try partial ratio for substring matches
        partial = fuzz.partial_ratio(kalshi_title, polymarket_question) / 100.0
        # Use token sort ratio for word order independence
        token_sort = fuzz.token_sort_ratio(kalshi_title, polymarket_question) / 100.0
        # Return the maximum of all methods
        return max(ratio, partial, token_sort)
    except ImportError:
        try:
            from fuzzywuzzy import fuzz
            ratio = fuzz.ratio(kalshi_title, polymarket_question) / 100.0
            partial = fuzz.partial_ratio(kalshi_title, polymarket_question) / 100.0
            token_sort = fuzz.token_sort_ratio(kalshi_title, polymarket_question) / 100.0
            return max(ratio, partial, token_sort)
        except ImportError:
            # Fallback to difflib
            from difflib import SequenceMatcher
            return SequenceMatcher(None, kalshi_title.lower(), polymarket_question.lower()).ratio()


def token_based_match(kalshi_title: str, polymarket_question: str) -> float:
    """
    Token-based matching using Jaccard similarity on word sets.
    Returns similarity score between 0 and 1.
    """
    # Normalize and split into words
    kalshi_words = set(normalize_text(kalshi_title).split())
    poly_words = set(normalize_text(polymarket_question).split())
    
    if not kalshi_words or not poly_words:
        return 0.0
    
    # Calculate Jaccard similarity
    intersection = len(kalshi_words & poly_words)
    union = len(kalshi_words | poly_words)
    
    if union == 0:
        return 0.0
    
    return intersection / union


def semantic_similarity_matching(
    kalshi_markets: List[Dict],
    polymarket_markets: List[Dict],
    similarity_threshold: float = 0.7,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    filter_by_years: bool = True,
    max_year_diff: int = 1
) -> List[Dict]:
    """
    Match markets using semantic similarity with sentence transformers.
    
    Uses embedding-based cosine similarity to find semantically similar markets
    even when wording differs.
    
    Args:
        kalshi_markets: List of Kalshi market dictionaries
        polymarket_markets: List of Polymarket market dictionaries
        similarity_threshold: Minimum cosine similarity score (0-1)
        model_name: Sentence transformer model to use
        batch_size: Batch size for encoding
        filter_by_years: If True, filter out matches with incompatible years
        max_year_diff: Maximum year difference to allow (default: 1)
    
    Returns:
        List of match dictionaries with scores and details
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        print("Error: sentence-transformers or scikit-learn not installed.")
        print("Install with: pip install sentence-transformers scikit-learn")
        return []
    
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kwargs: x
    
    print(f"Loading sentence transformer model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    # Extract texts
    kalshi_texts = []
    kalshi_indices = []
    for i, market in enumerate(kalshi_markets):
        title = market.get("title", "")
        if title:
            kalshi_texts.append(title)
            kalshi_indices.append(i)
    
    poly_texts = []
    poly_indices = []
    for i, market in enumerate(polymarket_markets):
        question = market.get("question", "")
        if question:
            poly_texts.append(question)
            poly_indices.append(i)
    
    if not kalshi_texts or not poly_texts:
        print("No valid texts found for matching")
        return []
    
    print(f"Encoding {len(kalshi_texts)} Kalshi texts and {len(poly_texts)} Polymarket texts...")
    
    # Encode all texts
    kalshi_embeddings = model.encode(
        kalshi_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    poly_embeddings = model.encode(
        poly_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    print("Computing similarity matrix...")
    # Compute cosine similarity matrix
    similarity_matrix = cosine_similarity(kalshi_embeddings, poly_embeddings)
    
    # Find matches above threshold
    matches = []
    total_comparisons = len(kalshi_indices) * len(poly_indices)
    
    with tqdm(total=total_comparisons, desc="Finding matches", unit="comparisons") as pbar:
        for i, kalshi_idx in enumerate(kalshi_indices):
            for j, poly_idx in enumerate(poly_indices):
                similarity = float(similarity_matrix[i, j])
                
                if similarity >= similarity_threshold:
                    kalshi_market = kalshi_markets[kalshi_idx]
                    poly_market = polymarket_markets[poly_idx]
                    kalshi_title = kalshi_market.get("title", "")
                    poly_question = poly_market.get("question", "")
                    
                    # Filter by years if enabled
                    if filter_by_years:
                        if not years_compatible(kalshi_market, poly_market, max_year_diff):
                            pbar.update(1)
                            continue
                    
                    # Create match info only if we pass all filters
                    match_info = {
                        "kalshi_ticker": kalshi_market.get("ticker"),
                        "kalshi_title": kalshi_title,
                        "kalshi_url": get_kalshi_url(kalshi_market.get("ticker")),
                        "polymarket_slug": poly_market.get("market_slug"),
                        "polymarket_question": poly_question,
                        "polymarket_url": get_polymarket_url(
                            poly_market.get("market_slug"),
                            poly_market.get("condition_id")
                        ),
                        "scores": {
                            "semantic_similarity": similarity
                        },
                        "overall_score": similarity,
                        "match_method": "semantic",
                        "kalshi_market": kalshi_market,
                        "polymarket_market": poly_market
                    }
                    matches.append(match_info)
                
                pbar.update(1)
            else:
                pbar.update(1)
    
    # Sort by similarity score descending
    matches.sort(key=lambda x: x["overall_score"], reverse=True)
    
    return matches


def text_based_matching(
    kalshi_markets: List[Dict],
    polymarket_markets: List[Dict],
    fuzzy_threshold: float = 0.7,
    token_threshold: float = 0.5,
    substring_threshold: float = 0.6,
    show_all_scores: bool = False,
    filter_by_years: bool = True,
    max_year_diff: int = 1
) -> List[Dict]:
    """
    Match markets using text-based approaches:
    1. Exact matching
    2. Substring matching
    3. Fuzzy string matching
    4. Token-based matching
    
    Args:
        kalshi_markets: List of Kalshi market dictionaries
        polymarket_markets: List of Polymarket market dictionaries
        fuzzy_threshold: Minimum fuzzy match score (0-1)
        token_threshold: Minimum token match score (0-1)
        substring_threshold: Minimum substring match score (0-1)
        show_all_scores: If True, include all comparisons even below threshold
        filter_by_years: If True, filter out matches with incompatible years
        max_year_diff: Maximum year difference to allow (default: 1)
    
    Returns:
        List of match dictionaries with scores and details
    """
    matches = []
    all_comparisons = [] if show_all_scores else None
    
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kwargs: x
    
    total_comparisons = len(kalshi_markets) * len(polymarket_markets)
    
    with tqdm(total=total_comparisons, desc="Text matching", unit="comparisons") as pbar:
        for kalshi_market in kalshi_markets:
            kalshi_title = kalshi_market.get("title", "")
            if not kalshi_title:
                continue
            
            for poly_market in polymarket_markets:
                poly_question = poly_market.get("question", "")
                if not poly_question:
                    pbar.update(1)
                    continue
            
            # Filter by years if enabled
            if filter_by_years:
                if not years_compatible(kalshi_market, poly_market, max_year_diff):
                    pbar.update(1)
                    continue
            
            # Calculate all matching scores
            exact = exact_match(kalshi_title, poly_question)
            substring_match_result, substring_score = substring_match(kalshi_title, poly_question)
            fuzzy_score = fuzzy_match(kalshi_title, poly_question)
            token_score = token_based_match(kalshi_title, poly_question)
            
            # Determine if this is a match based on any method
            is_match = (
                exact or
                (substring_match_result and substring_score >= substring_threshold) or
                (fuzzy_score >= fuzzy_threshold) or
                (token_score >= token_threshold)
            )
            
            # Store all comparisons if requested
            if show_all_scores and not is_match:
                max_score = max(fuzzy_score, token_score, substring_score)
                if max_score > 0.2:  # Only store if there's some similarity
                    all_comparisons.append({
                        "kalshi_title": kalshi_title,
                        "polymarket_question": poly_question,
                        "scores": {
                            "fuzzy": fuzzy_score,
                            "token": token_score,
                            "substring": substring_score
                        },
                        "max_score": max_score
                    })
            
            if is_match:
                # Calculate overall score (weighted average)
                scores = {
                    "exact": 1.0 if exact else 0.0,
                    "substring": substring_score if substring_match_result else 0.0,
                    "fuzzy": fuzzy_score,
                    "token": token_score
                }
                
                # Overall score: prioritize exact > fuzzy > token > substring
                if exact:
                    overall_score = 1.0
                elif fuzzy_score >= fuzzy_threshold:
                    overall_score = fuzzy_score
                elif token_score >= token_threshold:
                    overall_score = token_score
                elif substring_match_result:
                    overall_score = substring_score
                else:
                    overall_score = max(fuzzy_score, token_score, substring_score)
                
                match_info = {
                    "kalshi_ticker": kalshi_market.get("ticker"),
                    "kalshi_title": kalshi_title,
                    "kalshi_url": get_kalshi_url(kalshi_market.get("ticker")),
                    "polymarket_slug": poly_market.get("market_slug"),
                    "polymarket_question": poly_question,
                    "polymarket_url": get_polymarket_url(
                        poly_market.get("market_slug"),
                        poly_market.get("condition_id")
                    ),
                    "scores": scores,
                    "overall_score": overall_score,
                    "match_method": (
                        "exact" if exact else
                        "fuzzy" if fuzzy_score >= fuzzy_threshold else
                        "token" if token_score >= token_threshold else
                        "substring"
                    ),
                    "kalshi_market": kalshi_market,
                    "polymarket_market": poly_market
                }
                matches.append(match_info)
    
    # Sort by overall score descending
    matches.sort(key=lambda x: x["overall_score"], reverse=True)
    
    # If showing all scores, add top comparisons
    if show_all_scores and all_comparisons:
        all_comparisons.sort(key=lambda x: x["max_score"], reverse=True)
        print(f"\nTop near-matches (below threshold):")
        for comp in all_comparisons[:10]:
            print(f"  Score: {comp['max_score']:.3f}")
            print(f"    Kalshi: {comp['kalshi_title'][:70]}")
            print(f"    Poly: {comp['polymarket_question'][:70]}")
    
    return matches


def extract_years(text: str) -> List[int]:
    """
    Extract all 4-digit years from text.
    Returns list of years found.
    """
    if not text:
        return []
    # Find all 4-digit numbers that look like years (1900-2100)
    year_pattern = r'\b(19\d{2}|20\d{2})\b'
    years = re.findall(year_pattern, text)
    return [int(y) for y in years]


def extract_years_from_market(kalshi_market: Dict, poly_market: Dict) -> Tuple[List[int], List[int]]:
    """
    Extract years from all relevant fields in both markets.
    Checks title, subtitle, ticker, and other fields.
    """
    kalshi_texts = [
        kalshi_market.get("title", ""),
        kalshi_market.get("subtitle", ""),
        kalshi_market.get("ticker", ""),
        kalshi_market.get("series_ticker", "")
    ]
    kalshi_years = set()
    for text in kalshi_texts:
        if text:
            kalshi_years.update(extract_years(str(text)))
    
    poly_texts = [
        poly_market.get("question", ""),
        poly_market.get("description", ""),
        poly_market.get("market_slug", ""),
        poly_market.get("condition_id", "")
    ]
    poly_years = set()
    for text in poly_texts:
        if text:
            poly_years.update(extract_years(str(text)))
    
    return list(kalshi_years), list(poly_years)


def years_compatible(kalshi_market: Dict, poly_market: Dict, max_year_diff: int = 1) -> bool:
    """
    Check if years in two markets are compatible (within max_year_diff).
    Checks all relevant fields (title, subtitle, ticker, etc.).
    If no years found in either, return True (don't filter).
    If years found in both, they must be within max_year_diff.
    If only one has years, allow it (be lenient) - the market might be about the same event.
    """
    kalshi_years, poly_years = extract_years_from_market(kalshi_market, poly_market)
    
    # If no years in either, don't filter
    if not kalshi_years and not poly_years:
        return True
    
    # If years in both, check compatibility
    if kalshi_years and poly_years:
        # Check if any year pairs are within the threshold
        for k_year in kalshi_years:
            for p_year in poly_years:
                if abs(k_year - p_year) <= max_year_diff:
                    return True
        # No compatible years found
        return False
    
    # If years in one but not the other, be lenient - allow it
    # This handles cases like "Top Spotify Artist 2025" vs "Top Artist on Spotify"
    # where one platform includes the year and the other doesn't
    return True


def parse_date(date_str: Optional[str]) -> Optional[datetime]:
    """
    Parse date string from either Kalshi or Polymarket format.
    Returns None if parsing fails.
    """
    if not date_str:
        return None
    try:
        # Handle both formats
        return date_parser.parse(date_str)
    except (ValueError, TypeError):
        return None


def date_overlap_score(
    kalshi_market: Dict,
    poly_market: Dict,
    max_days_diff: int = 30
) -> Tuple[bool, float]:
    """
    Check if markets have overlapping expiration/end dates.
    Returns (has_overlap, proximity_score).
    proximity_score: 1.0 if same day, decreases with days difference, 0 if > max_days_diff
    """
    # Get dates
    kalshi_date = None
    for date_field in ["expiration_time", "close_time"]:
        date_str = kalshi_market.get(date_field)
        if date_str:
            kalshi_date = parse_date(date_str)
            if kalshi_date:
                break
    
    poly_date = None
    date_str = poly_market.get("end_date_iso")
    if date_str:
        poly_date = parse_date(date_str)
    
    if not kalshi_date or not poly_date:
        # If we can't parse dates, don't penalize (return neutral score)
        return True, 0.5
    
    # Calculate days difference
    days_diff = abs((kalshi_date - poly_date).days)
    
    if days_diff > max_days_diff:
        return False, 0.0
    
    # Calculate proximity score (1.0 for same day, decreases linearly)
    proximity_score = max(0.0, 1.0 - (days_diff / max_days_diff))
    
    return True, proximity_score


def category_tag_overlap(
    kalshi_market: Dict,
    poly_market: Dict
) -> float:
    """
    Calculate category/tag overlap score.
    Returns score between 0 and 1.
    """
    # Kalshi category (often null, but check)
    kalshi_category = kalshi_market.get("category")
    kalshi_tags = set()
    if kalshi_category:
        kalshi_tags.add(str(kalshi_category).lower())
    
    # Polymarket tags
    poly_tags = set()
    tags = poly_market.get("tags", [])
    if tags:
        for tag in tags:
            if tag:
                poly_tags.add(str(tag).lower())
    
    if not kalshi_tags and not poly_tags:
        return 0.5  # Neutral if no tags
    
    if not kalshi_tags or not poly_tags:
        return 0.0  # No overlap if one has tags and other doesn't
    
    # Calculate Jaccard similarity
    intersection = len(kalshi_tags & poly_tags)
    union = len(kalshi_tags | poly_tags)
    
    if union == 0:
        return 0.0
    
    return intersection / union


def outcome_structure_match(
    kalshi_market: Dict,
    poly_market: Dict
) -> float:
    """
    Check if markets have similar outcome structures (both binary, etc.).
    Returns score between 0 and 1.
    """
    # Kalshi: binary markets have yes_bid/no_bid
    kalshi_is_binary = (
        kalshi_market.get("yes_bid") is not None and
        kalshi_market.get("no_bid") is not None
    )
    
    # Polymarket: check tokens
    poly_tokens = poly_market.get("tokens", [])
    poly_is_binary = len(poly_tokens) == 2
    
    if kalshi_is_binary == poly_is_binary:
        return 1.0 if kalshi_is_binary else 0.5  # Prefer binary matches
    else:
        return 0.0


def hybrid_multi_stage_matching(
    kalshi_markets: List[Dict],
    polymarket_markets: List[Dict],
    # Text matching parameters
    fuzzy_threshold: float = 0.6,
    token_threshold: float = 0.4,
    substring_threshold: float = 0.5,
    # Semantic matching parameters
    semantic_threshold: float = 0.6,
    use_semantic: bool = True,
    semantic_model: str = "all-MiniLM-L6-v2",
    # Date filtering
    date_filter_enabled: bool = True,
    max_days_diff: int = 30,
    filter_by_years: bool = True,
    max_year_diff: int = 1,
    # Scoring weights
    weight_text: float = 0.4,
    weight_semantic: float = 0.3,
    weight_date: float = 0.15,
    weight_category: float = 0.1,
    weight_outcome: float = 0.05,
    # Overall threshold
    overall_threshold: float = 0.65
) -> List[Dict]:
    """
    Hybrid multi-stage matching combining all approaches.
    
    Stages:
    1. Date overlap filtering (optional)
    2. Text-based matching (exact, fuzzy, token, substring)
    3. Semantic similarity matching (optional)
    4. Category/tag matching
    5. Outcome structure matching
    6. Weighted scoring
    
    Args:
        kalshi_markets: List of Kalshi market dictionaries
        polymarket_markets: List of Polymarket market dictionaries
        fuzzy_threshold: Minimum fuzzy match score for text matching
        token_threshold: Minimum token match score for text matching
        substring_threshold: Minimum substring match score
        semantic_threshold: Minimum semantic similarity score
        use_semantic: Whether to use semantic similarity (requires sentence-transformers)
        semantic_model: Model name for semantic matching
        date_filter_enabled: Whether to filter by date overlap first
        max_days_diff: Maximum days difference for date overlap
        weight_text: Weight for text-based scores (0-1)
        weight_semantic: Weight for semantic similarity (0-1)
        weight_date: Weight for date proximity (0-1)
        weight_category: Weight for category/tag overlap (0-1)
        weight_outcome: Weight for outcome structure match (0-1)
        overall_threshold: Minimum overall weighted score to consider a match
    
    Returns:
        List of match dictionaries with detailed scores
    """
    matches = []
    
    # Load semantic model if needed
    semantic_model_obj = None
    kalshi_embeddings = None
    poly_embeddings = None
    
    if use_semantic:
        try:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np
            
            print("Loading semantic model for hybrid matching...")
            semantic_model_obj = SentenceTransformer(semantic_model)
            
            # Pre-encode all texts
            kalshi_texts = [m.get("title", "") for m in kalshi_markets if m.get("title")]
            poly_texts = [m.get("question", "") for m in polymarket_markets if m.get("question")]
            
            if kalshi_texts and poly_texts:
                print("Encoding texts for semantic matching...")
                kalshi_embeddings = semantic_model_obj.encode(kalshi_texts, show_progress_bar=False)
                poly_embeddings = semantic_model_obj.encode(poly_texts, show_progress_bar=False)
                print("Semantic encoding complete.")
        except ImportError:
            print("Warning: sentence-transformers not available, skipping semantic matching")
            use_semantic = False
    
    # Normalize weights
    total_weight = weight_text + weight_semantic + weight_date + weight_category + weight_outcome
    if total_weight > 0:
        weight_text /= total_weight
        weight_semantic /= total_weight
        weight_date /= total_weight
        weight_category /= total_weight
        weight_outcome /= total_weight
    
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kwargs: x
    
    total_comparisons = len(kalshi_markets) * len(polymarket_markets)
    print(f"\nProcessing {len(kalshi_markets)} × {len(polymarket_markets)} = {total_comparisons} comparisons...")
    
    with tqdm(total=total_comparisons, desc="Hybrid matching", unit="comparisons") as pbar:
        for i, kalshi_market in enumerate(kalshi_markets):
            kalshi_title = kalshi_market.get("title", "")
            if not kalshi_title:
                continue
            
            for j, poly_market in enumerate(polymarket_markets):
                poly_question = poly_market.get("question", "")
                if not poly_question:
                    pbar.update(1)
                    continue
            
            # Stage 1: Year compatibility filtering (strict)
            if filter_by_years:
                if not years_compatible(kalshi_market, poly_market, max_year_diff):
                    pbar.update(1)
                    continue  # Skip if years are incompatible
            
            # Stage 2: Date overlap filtering
            if date_filter_enabled:
                has_date_overlap, date_score = date_overlap_score(
                    kalshi_market, poly_market, max_days_diff
                )
                if not has_date_overlap:
                    pbar.update(1)
                    continue  # Skip if dates don't overlap
            else:
                date_score = 0.5  # Neutral if not filtering
            
            # Stage 3: Text-based matching
            exact = exact_match(kalshi_title, poly_question)
            substring_match_result, substring_score = substring_match(kalshi_title, poly_question)
            fuzzy_score = fuzzy_match(kalshi_title, poly_question)
            token_score = token_based_match(kalshi_title, poly_question)
            
            # Best text score
            text_score = max(
                1.0 if exact else 0.0,
                fuzzy_score,
                token_score,
                substring_score if substring_match_result else 0.0
            )
            
            # Stage 4: Semantic similarity
            semantic_score = 0.0
            if use_semantic and kalshi_embeddings is not None and poly_embeddings is not None:
                try:
                    semantic_score = float(cosine_similarity(
                        kalshi_embeddings[i:i+1],
                        poly_embeddings[j:j+1]
                    )[0, 0])
                except:
                    semantic_score = 0.0
            
            # Stage 5: Category/tag overlap
            category_score = category_tag_overlap(kalshi_market, poly_market)
            
            # Stage 6: Outcome structure
            outcome_score = outcome_structure_match(kalshi_market, poly_market)
            
            # Stage 7: Weighted scoring
            overall_score = (
                weight_text * text_score +
                weight_semantic * semantic_score +
                weight_date * date_score +
                weight_category * category_score +
                weight_outcome * outcome_score
            )
            
            # Only include if above threshold
            if overall_score >= overall_threshold:
                match_info = {
                    "kalshi_ticker": kalshi_market.get("ticker"),
                    "kalshi_title": kalshi_title,
                    "kalshi_url": get_kalshi_url(kalshi_market.get("ticker")),
                    "polymarket_slug": poly_market.get("market_slug"),
                    "polymarket_question": poly_question,
                    "polymarket_url": get_polymarket_url(
                        poly_market.get("market_slug"),
                        poly_market.get("condition_id")
                    ),
                    "scores": {
                        "text": text_score,
                        "semantic": semantic_score,
                        "date": date_score,
                        "category": category_score,
                        "outcome": outcome_score,
                        "text_details": {
                            "exact": 1.0 if exact else 0.0,
                            "fuzzy": fuzzy_score,
                            "token": token_score,
                            "substring": substring_score if substring_match_result else 0.0
                        }
                    },
                    "overall_score": overall_score,
                    "match_method": "hybrid",
                    "kalshi_market": kalshi_market,
                    "polymarket_market": poly_market
                }
                matches.append(match_info)
            
            pbar.update(1)
    
    # Sort by overall score descending
    matches.sort(key=lambda x: x["overall_score"], reverse=True)
    
    return matches


def load_markets_from_files(
    kalshi_file: str = "kalshi_markets.json",
    polymarket_file: str = "polymarket_markets.json"
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load market data from JSON files.
    
    Returns:
        Tuple of (kalshi_markets, polymarket_markets)
    """
    with open(kalshi_file, 'r', encoding='utf-8') as f:
        kalshi_data = json.load(f)
        kalshi_markets = kalshi_data.get("markets", [])
    
    with open(polymarket_file, 'r', encoding='utf-8') as f:
        poly_data = json.load(f)
        polymarket_markets = poly_data.get("markets", [])
    
    return kalshi_markets, polymarket_markets


def save_matches(matches: List[Dict], output_file: str = "market_matches_text_based.json", method_name: str = "text_based"):
    """
    Save match results to JSON file.
    """
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "matching_method": method_name,
        "total_matches": len(matches),
        "matches": matches
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"Saved {len(matches)} matches to {output_file}")


def print_matches_summary(matches: List[Dict], limit: int = 10, method: str = "text_based"):
    """
    Print a summary of matches to console.
    """
    print(f"\nFound {len(matches)} total matches")
    print("\nTop matches:")
    print("=" * 100)
    
    for i, match in enumerate(matches[:limit], 1):
        print(f"\n{i}. Match (Score: {match['overall_score']:.3f}, Method: {match['match_method']})")
        print(f"   Kalshi: {match['kalshi_title'][:80]}")
        print(f"   Ticker: {match['kalshi_ticker']}")
        kalshi_url = match.get('kalshi_url', '')
        if kalshi_url:
            print(f"   Kalshi URL: {kalshi_url}")
        print(f"   Polymarket: {match['polymarket_question'][:80]}")
        print(f"   Slug: {match['polymarket_slug']}")
        poly_url = match.get('polymarket_url', '')
        if poly_url:
            print(f"   Polymarket URL: {poly_url}")
        
        scores = match.get('scores', {})
        if method == "semantic":
            print(f"   Semantic Similarity: {scores.get('semantic_similarity', 0):.3f}")
        elif method == "hybrid":
            print(f"   Scores - Text: {scores.get('text', 0):.3f}, "
                  f"Semantic: {scores.get('semantic', 0):.3f}, "
                  f"Date: {scores.get('date', 0):.3f}, "
                  f"Category: {scores.get('category', 0):.3f}, "
                  f"Outcome: {scores.get('outcome', 0):.3f}")
        else:
            print(f"   Scores - Exact: {scores.get('exact', 0):.2f}, "
                  f"Fuzzy: {scores.get('fuzzy', 0):.3f}, "
                  f"Token: {scores.get('token', 0):.3f}, "
                  f"Substring: {scores.get('substring', 0):.3f}")


def save_matches_txt(matches: List[Dict], output_file: str, method_name: str):
    """
    Save matches to human-readable text file with clickable links.
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Market Matches - {method_name.replace('_', ' ').title()} Matching\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Matches: {len(matches)}\n")
        f.write("=" * 100 + "\n\n")
        
        for i, match in enumerate(matches, 1):
            f.write(f"{i}. Match (Score: {match['overall_score']:.3f}, Method: {match['match_method']})\n")
            f.write(f"   Kalshi Ticker: {match['kalshi_ticker']}\n")
            f.write(f"   Kalshi Title: {match['kalshi_title']}\n")
            kalshi_url = match.get('kalshi_url', '')
            if kalshi_url:
                f.write(f"   Kalshi URL: {kalshi_url}\n")
            f.write(f"   Polymarket Slug: {match['polymarket_slug']}\n")
            f.write(f"   Polymarket Question: {match['polymarket_question']}\n")
            poly_url = match.get('polymarket_url', '')
            if poly_url:
                f.write(f"   Polymarket URL: {poly_url}\n")
            f.write(f"   Scores:\n")
            
            scores = match.get('scores', {})
            if method_name == "semantic":
                f.write(f"     - Semantic Similarity: {scores.get('semantic_similarity', 0):.3f}\n")
            elif method_name == "hybrid":
                f.write(f"     - Text: {scores.get('text', 0):.3f}\n")
                f.write(f"     - Semantic: {scores.get('semantic', 0):.3f}\n")
                f.write(f"     - Date: {scores.get('date', 0):.3f}\n")
                f.write(f"     - Category: {scores.get('category', 0):.3f}\n")
                f.write(f"     - Outcome: {scores.get('outcome', 0):.3f}\n")
                text_details = scores.get('text_details', {})
                if text_details:
                    f.write(f"     Text Details:\n")
                    f.write(f"       - Exact: {text_details.get('exact', 0):.3f}\n")
                    f.write(f"       - Fuzzy: {text_details.get('fuzzy', 0):.3f}\n")
                    f.write(f"       - Token: {text_details.get('token', 0):.3f}\n")
                    f.write(f"       - Substring: {text_details.get('substring', 0):.3f}\n")
            else:
                f.write(f"     - Exact: {scores.get('exact', 0):.3f}\n")
                f.write(f"     - Fuzzy: {scores.get('fuzzy', 0):.3f}\n")
                f.write(f"     - Token: {scores.get('token', 0):.3f}\n")
                f.write(f"     - Substring: {scores.get('substring', 0):.3f}\n")
            
            f.write("\n" + "-" * 100 + "\n\n")


if __name__ == "__main__":
    import sys
    
    # Allow running specific methods via command line
    methods_to_run = sys.argv[1:] if len(sys.argv) > 1 else ["text", "semantic"]
    
    print("Loading markets...")
    kalshi_markets, polymarket_markets = load_markets_from_files()
    
    print(f"Loaded {len(kalshi_markets)} Kalshi markets")
    print(f"Loaded {len(polymarket_markets)} Polymarket markets")
    
    # Run text-based matching
    if "text" in methods_to_run or "all" in methods_to_run:
        print("\n" + "="*100)
        print("METHOD 1: Text-Based Matching")
        print("="*100)
        matches_text = text_based_matching(
            kalshi_markets,
            polymarket_markets,
            fuzzy_threshold=0.7,
            token_threshold=0.5,
            substring_threshold=0.6
        )
        
        print_matches_summary(matches_text, limit=20, method="text_based")
        save_matches(matches_text, "market_matches_text_based.json", "text_based")
        save_matches_txt(matches_text, "market_matches_text_based.txt", "text_based")
        print(f"\nSaved human-readable format to market_matches_text_based.txt")
    
    # Run semantic similarity matching
    if "semantic" in methods_to_run or "all" in methods_to_run:
        print("\n" + "="*100)
        print("METHOD 2: Semantic Similarity Matching")
        print("="*100)
        matches_semantic = semantic_similarity_matching(
            kalshi_markets,
            polymarket_markets,
            similarity_threshold=0.7,
            model_name="all-MiniLM-L6-v2"
        )
        
        print_matches_summary(matches_semantic, limit=20, method="semantic")
        save_matches(matches_semantic, "market_matches_semantic.json", "semantic")
        save_matches_txt(matches_semantic, "market_matches_semantic.txt", "semantic")
        print(f"\nSaved human-readable format to market_matches_semantic.txt")
    
    # Run hybrid multi-stage matching
    if "hybrid" in methods_to_run or "all" in methods_to_run:
        print("\n" + "="*100)
        print("METHOD 3: Hybrid Multi-Stage Matching")
        print("="*100)
        matches_hybrid = hybrid_multi_stage_matching(
            kalshi_markets,
            polymarket_markets,
            fuzzy_threshold=0.6,
            token_threshold=0.4,
            substring_threshold=0.5,
            semantic_threshold=0.6,
            use_semantic=True,
            date_filter_enabled=True,
            max_days_diff=30,
            weight_text=0.4,
            weight_semantic=0.3,
            weight_date=0.15,
            weight_category=0.1,
            weight_outcome=0.05,
            overall_threshold=0.65
        )
        
        print_matches_summary(matches_hybrid, limit=20, method="hybrid")
        save_matches(matches_hybrid, "market_matches_hybrid.json", "hybrid")
        save_matches_txt(matches_hybrid, "market_matches_hybrid.txt", "hybrid")
        print(f"\nSaved human-readable format to market_matches_hybrid.txt")

