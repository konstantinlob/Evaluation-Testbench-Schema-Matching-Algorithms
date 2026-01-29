def filter_matches(matches, threshold=1):
    return [
        {pair: score for pair, score in match.items() if score >= threshold}
        for match in matches
    ]

