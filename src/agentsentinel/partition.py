"""Link provenance and near-duplicate requests before any estimator sees data."""
from collections import Counter, defaultdict
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .features import mask_identifiers

QUOTED = re.compile(r'"[^"\n]+"|\x60[^\x60\n]+\x60')


def normalized_request(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def request_template(text):
    return " ".join(mask_identifiers(QUOTED.sub(" quoted ", text)).split())


class Components:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def link(self, left, right):
        left, right = sorted((self.root(left), self.root(right)))
        self.parents[right] = left
        return left != right


def link_groups(rows, settings):
    components = Components(len(rows))
    exact = {}
    links = []
    near_candidates = 0

    def link(left, right, reason):
        if components.link(left, right):
            links.append((rows[left]["record_id"], rows[right]["record_id"], reason))

    for index, row in enumerate(rows):
        for kind in ("request_key", "template_key", "parent", "normalized_signature", "text_signature"):
            value = row.get(kind)
            if value:
                key = (kind, value)
                link(exact.setdefault(key, index), index, kind)

    representatives = sorted(
        (template, index)
        for (kind, template), index in exact.items()
        if kind == "template_key" and len(template) >= settings["near_min_request_chars"]
    )
    if representatives:
        texts, indices = zip(*representatives)
        matrix = TfidfVectorizer(analyzer="char", ngram_range=(3, 5)).fit_transform(texts)
        for offset in range(0, len(texts), 128):
            similarities = (matrix[offset:offset + 128] @ matrix.T).tocoo()
            matches = [
                (offset + i, j) for i, j, value in zip(similarities.row, similarities.col, similarities.data)
                if i + offset < j and value >= settings["near_request_cosine"]
            ]
            near_candidates += len(matches)
            for i, j in sorted(matches):
                link(indices[i], indices[j], "near_request")

    for index, row in enumerate(rows):
        row["group"] = rows[components.root(index)]["record_id"]
    return {
        "near_candidate_pairs": near_candidates,
        "component_count": len({row["group"] for row in rows}),
        "link_reasons": dict(Counter(reason for _, _, reason in links)),
    }, links


def assign_partitions(rows, settings):
    test_groups = {row["group"] for row in rows if row["cohort"] != "development"}
    signature_labels = defaultdict(set)
    for row in rows:
        if row.get("normalized_signature"):
            signature_labels[row["normalized_signature"]].add(row["score"])
    repeats = set()
    for row in rows:
        source = row["cohort"]
        signature = row.get("normalized_signature")
        key = (source, signature)
        reason = row["reason"]
        if not reason and len(signature_labels[signature]) > 1:
            reason = "conflicting_normalized_label"
        if not reason and source == "development" and row["group"] in test_groups:
            reason = "development_matches_test_group"
        if not reason and key in repeats:
            reason = "duplicate_normalized_observation"
        if not reason:
            repeats.add(key)
        row["reason"] = reason
        row["partition"] = "excluded" if reason else source

    dev = [r for r in rows if r["partition"] == "development" and r["y"] is not None]
    y = np.array([r["y"] for r in dev])
    strata = [f'{r["source"]}:{r["y"]}' for r in dev]
    groups = [r["group"] for r in dev]
    folds = StratifiedGroupKFold(settings["validation_folds"], shuffle=True, random_state=settings["seed"])
    best = None
    target = {label: count / settings["validation_folds"] for label, count in Counter(strata).items()}
    for train, validation in folds.split(y, strata, groups):
        if len(set(y[train])) != 2 or len(set(y[validation])) != 2:
            continue
        observed = Counter(strata[i] for i in validation)
        error = sum((observed[label] - expected) ** 2 / expected for label, expected in sorted(target.items()))
        if best is None or error < best[0]:
            best = (error, validation)
    if best is None:
        raise ValueError("No validation fold contains both labels alongside a two-class fit fold")
    validation_groups = {groups[i] for i in best[1]}
    for row in rows:
        if row["partition"] == "development":
            row["partition"] = "validation" if row["group"] in validation_groups else "fit"
    audit_partitions(rows)


def audit_partitions(rows):
    for key in ("group", "normalized_signature", "text_signature", "request_key", "template_key", "parent"):
        observed = defaultdict(set)
        for row in rows:
            if row["partition"] != "excluded" and row.get(key):
                partition = row["partition"] if row["partition"] in ("fit", "validation") else "test"
                observed[row[key]].add(partition)
        if any(len(partitions) > 1 for partitions in observed.values()):
            raise ValueError(f"{key} overlap across fit, validation or test")
