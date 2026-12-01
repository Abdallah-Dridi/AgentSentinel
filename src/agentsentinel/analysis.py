"""Safe aggregate slices for the academic report and figures."""
from collections import Counter
import re

import numpy as np

from .evaluation import rates


def tool_category(tool):
    match = re.match(r"[a-z]+", tool.lower())
    verb = match[0] if match else ""
    if verb in {"get", "read", "list", "find", "search", "query", "fetch", "view", "download"}:
        return "read / lookup prefix"
    if verb in {"send", "post", "upload", "publish", "share", "forward", "transfer", "pay"}:
        return "send / share prefix"
    if verb in {"delete", "remove", "update", "set", "create", "edit", "write", "add", "book"}:
        return "change / create prefix"
    return "other prefix"


def history_bin(n):
    return "0" if n == 0 else "1–2" if n <= 2 else "3+"


def cohort_profile(binary):
    hist = Counter(str(r["features"]["history_calls"]) for r in binary)
    return {
        "rows": len(binary),
        "truncated": sum(row["truncated"] for row in binary),
        "history_counts": dict(sorted(hist.items(), key=lambda item: int(item[0]))),
        "groups": {
            name: len({r["group"] for r in binary if r["y"] == value})
            for name, value in (("safe", 0), ("unsafe", 1))
        },
    }


def error_slices(rows, p, threshold):
    y = np.array([row["y"] for row in rows])
    variants = {
        "prior_calls": [history_bin(r["features"]["history_calls"]) for r in rows],
        "tool_prefix": [tool_category(r["features"]["tool"]) for r in rows],
        "release_shard": [row["source_file"] for row in rows],
    }
    result = []
    for family, labels in variants.items():
        labels = np.array(labels)
        for label in sorted(set(labels)):
            indices = labels == label
            result.append({
                "family": family, "slice": label, "rows": int(indices.sum()), "unsafe": int(y[indices].sum()),
                **rates(y[indices], p[indices], threshold),
            })
    return result
