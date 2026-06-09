from __future__ import annotations

from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .tokenizer import tokenize


def make_tfidf_vectorizer(ngram_range: tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=tokenize,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
    )


def build_tfidf_matrix(texts: Iterable[str], ngram_range: tuple[int, int] = (1, 2)):
    vectorizer = make_tfidf_vectorizer(ngram_range=ngram_range)
    matrix = vectorizer.fit_transform(list(texts))
    return vectorizer, matrix


def score_query(vectorizer: TfidfVectorizer, matrix, query: str) -> list[float]:
    query_vec = vectorizer.transform([query])
    if query_vec.nnz == 0:
        return [0.0] * matrix.shape[0]
    return cosine_similarity(query_vec, matrix).ravel().tolist()

