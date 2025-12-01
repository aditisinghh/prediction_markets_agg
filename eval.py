def optimal_hedge_detailed(PN_K, PY_K, PN_P, PY_P, SN):
    """
    Determines the optimal arbitrage hedge between Kalshi and PolyMarket,
    calculates min/max profit, percent profit, and total investment.
    Also returns a clear breakdown table of shares, prices, and costs.
    """
    
    # Decide where to buy YES and NO based on cheaper price
    if PN_K < PN_P:
        no_market = "Kalshi"
        no_price = PN_K
        yes_market = "PolyMarket"
        yes_price = PY_P
    else:
        no_market = "PolyMarket"
        no_price = PN_P
        yes_market = "Kalshi"
        yes_price = PY_K
    
    # Compute number of YES shares for max loss = 0
    SY = SN * (no_price / (1 - yes_price))
    
    # Investment per side
    cost_NO = SN * no_price
    cost_YES = SY * yes_price
    total_investment = cost_NO + cost_YES
    
    # Profit if YES happens
    profit_yes = SY * (1 - yes_price) - SN * no_price
    
    # Profit if NO happens
    profit_no = SN * (1 - no_price) - SY * yes_price
    
    # Min and max profit
    min_profit = min(profit_yes, profit_no)
    max_profit = max(profit_yes, profit_no)
    
    # Percent profit relative to total investment
    min_percent = (min_profit / total_investment) * 100
    max_percent = (max_profit / total_investment) * 100
    
    # Create a breakdown table
    breakdown = [
        {"Market": no_market, "Outcome": "NO", "Shares": SN, "Price_per_Share": no_price, "Cost": cost_NO},
        {"Market": yes_market, "Outcome": "YES", "Shares": SY, "Price_per_Share": yes_price, "Cost": cost_YES},
    ]
    
    return {
        "breakdown": breakdown,
        "total_investment": total_investment,
        "min_profit": min_profit,
        "max_profit": max_profit,
        "min_percent_profit": min_percent,
        "max_percent_profit": max_percent
    }


# Example usage
PN_K = 0.94
PY_K = 0.07
PN_P = 0.951
PY_P = 0.057
SN = 1000

result = optimal_hedge_detailed(PN_K, PY_K, PN_P, PY_P, SN)

# Print breakdown table
print("Investment Breakdown:")
for row in result["breakdown"]:
    print(f"{row['Outcome']} on {row['Market']}: {row['Shares']} shares × ${row['Price_per_Share']:.3f} = ${row['Cost']:.2f}")

print(f"\nTotal Investment: ${result['total_investment']:.2f}")
print(f"Min Profit: ${result['min_profit']:.2f} ({result['min_percent_profit']:.2f}%)")
print(f"Max Profit: ${result['max_profit']:.2f} ({result['max_percent_profit']:.2f}%)")
