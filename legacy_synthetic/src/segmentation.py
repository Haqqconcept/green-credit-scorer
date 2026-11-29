def assign_quadrant_and_product(prob_excluded: float, green_score: float, green_threshold: float = 60.0):
    high_excl = prob_excluded >= 0.50
    high_green = green_score >= green_threshold

    if high_excl and high_green:
        return (
            "Q1: Excluded but Green (Priority)",
            "Pay-As-You-Save Solar / Efficient Equipment Asset Lease",
            "High exclusion risk paired with strong energy/outage savings potential makes equipment-backed asset financing ideal.",
        )
    if not high_excl and high_green:
        return (
            "Q2: Included & Green",
            "Green Working Capital / Sustainability-Linked Credit Line",
            "Already banked with strong resource efficiency; eligible for working capital with green performance incentives.",
        )
    if high_excl and not high_green:
        return (
            "Q3: Excluded & Low Green",
            "Starter Savings + Basic Energy & Cash-Flow Onboarding",
            "Needs formal financial footprint and basic efficiency improvements before qualifying for larger asset credit.",
        )
    return (
        "Q4: Included & Low Green",
        "Standard Business Loan + Energy Efficiency Advisory",
        "Banked firm with room to cut energy costs/outage losses through targeted efficiency upgrades.",
    )