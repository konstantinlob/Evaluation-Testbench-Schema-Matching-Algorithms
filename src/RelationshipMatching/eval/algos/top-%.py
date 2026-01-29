def filter_matches(matches, percent=10):
    return [
        dict(sorted(match.items(), key=lambda x: x[1], reverse=True)[:max(1, int(len(match) * percent / 100))])
        for match in matches
    ]
