import numpy as np

from cinefind.evaluation import recall_at_k
from cinefind.indexing import exact_index, normalize


def test_normalize_has_unit_length():
    vectors = normalize(np.array([[3, 4], [1, 0]], dtype=np.float32))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_exact_index_returns_nearest_vector():
    vectors = normalize(np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32))
    _, ids = exact_index(vectors).search(np.array([[0, 1]], dtype=np.float32), 1)
    assert ids[0, 0] == 1


def test_recall_at_k():
    reference = np.array([[1, 2, 3], [4, 5, 6]])
    candidate = np.array([[1, 9, 3], [4, 5, 8]])
    assert recall_at_k(reference, candidate, 3) == 2 / 3

