from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity

from canonicalizer.normalization import normalize_keyword


@dataclass(frozen=True)
class CanonicalizationResult:
    canonical_by_keyword: dict[str, str]
    clusters: dict[str, list[str]]


def embed_keywords(
    keywords: list[str],
    model_name: str,
) -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        keywords,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings)


def cluster_keywords(
    keywords: list[str],
    embeddings: np.ndarray,
    similarity_threshold: float,
) -> list[int]:
    similarity = cosine_similarity(embeddings)
    distance = 1.0 - similarity
    clustering = AgglomerativeClustering(
        metric="precomputed",
        linkage="average",
        distance_threshold=1.0 - similarity_threshold,
        n_clusters=None,
    )
    return clustering.fit_predict(distance).tolist()


def pick_canonical(
    cluster_keywords: Iterable[str],
    original_counts: Counter,
) -> str:
    frequency = Counter(cluster_keywords)
    sorted_keywords = sorted(
        frequency.items(),
        key=lambda item: (-original_counts[item[0]], -item[1], len(item[0]), item[0]),
    )
    return sorted_keywords[0][0]


def canonicalize_keywords(
    keywords: Iterable[str],
    similarity_threshold: float = 0.9,
    model_name: str = "all-MiniLM-L6-v2",
) -> CanonicalizationResult:
    keyword_list = [keyword for keyword in keywords if keyword is not None]
    normalized = [normalize_keyword(keyword) for keyword in keyword_list]
    counts = Counter(normalized)
    embeddings = embed_keywords(normalized, model_name)
    labels = cluster_keywords(normalized, embeddings, similarity_threshold)

    clustered: dict[int, list[str]] = defaultdict(list)
    for keyword, label in zip(normalized, labels):
        clustered[label].append(keyword)

    canonical_by_keyword: dict[str, str] = {}
    clusters: dict[str, list[str]] = {}
    for cluster_keywords_list in clustered.values():
        canonical = pick_canonical(cluster_keywords_list, counts)
        unique_keywords = sorted(set(cluster_keywords_list))
        clusters[canonical] = unique_keywords
        for keyword in unique_keywords:
            canonical_by_keyword[keyword] = canonical

    return CanonicalizationResult(
        canonical_by_keyword=canonical_by_keyword,
        clusters=clusters,
    )
