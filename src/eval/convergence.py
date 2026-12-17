"""Explicit convergence-like summaries for v2 experiments."""


def first_hit_episode(values, threshold=0.8):
    """First index at or above threshold; this is not convergence."""
    for episode, value in enumerate(values):
        if float(value) >= threshold:
            return episode
    return None


def sustained_success_episode(values, threshold=0.8, k=5):
    """First episode starting a run of at least ``k`` successful episodes."""
    if k <= 0:
        raise ValueError("k must be positive")
    run = 0
    for episode, value in enumerate(values):
        run = run + 1 if float(value) >= threshold else 0
        if run >= k:
            return episode - k + 1
    return None


def reach_fraction(series, threshold=0.8, k=5, sustained=True):
    """Fraction of independent runs that reach the selected criterion."""
    fn = sustained_success_episode if sustained else first_hit_episode
    runs = list(series)
    return sum(fn(values, threshold, k) is not None if sustained
               else fn(values, threshold) is not None for values in runs) / len(runs) if runs else 0.0
