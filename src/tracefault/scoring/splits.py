"""Deterministic grouped folds. Labels are never consulted."""

import random
from collections import Counter, defaultdict


def assign_folds(
    groups: dict[str, str], domains: dict[str, str], folds: int, seed: int
) -> dict[str, int]:
    """Spread whole groups over folds, balancing each domain and then the total size."""
    members = defaultdict(list)
    for identifier in sorted(groups):
        members[groups[identifier]].append(identifier)
    for group, ids in members.items():
        if len({domains[i] for i in ids}) > 1:
            raise ValueError(f"Group {group} spans domains")
    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(members[g]))  # Stable, so ties keep the shuffled order.
    in_domain, total = Counter(), Counter()
    result = {}
    for group in order:
        ids = members[group]
        domain = domains[ids[0]]
        fold = min(range(folds), key=lambda f: (in_domain[domain, f], total[f], f))
        in_domain[domain, fold] += len(ids)
        total[fold] += len(ids)
        result.update(dict.fromkeys(ids, fold))
    return result
