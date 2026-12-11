import math
from itertools import combinations
from statistics import median

from .features import FEATURES

SCALES = (0.001, 1.0, 1.0)
LINEAR_TERMS = ((), *((feature,) for feature in FEATURES))
QUADRATIC_TERMS = (
    *LINEAR_TERMS,
    *(pair for pair in combinations(FEATURES, 2)),
    (FEATURES[0], FEATURES[0]),
    (FEATURES[1], FEATURES[1]),
)


def scaled(features):
    return {name: features[name] * scale for name, scale in zip(FEATURES, SCALES)}


def solve(matrix, targets):
    """Решение небольшой системы с выбором ведущего элемента по столбцу."""
    rows = [list(row) + [value] for row, value in zip(matrix, targets)]
    size = len(rows)
    for column in range(size):
        pivot = max(range(column, size), key=lambda index: abs(rows[index][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        if abs(divisor) < 1e-12:
            raise ValueError("Вырожденная система")
        rows[column] = [value / divisor for value in rows[column]]
        for index, row in enumerate(rows):
            if index != column:
                ratio = row[column]
                rows[index] = [a - ratio * b for a, b in zip(row, rows[column])]
    return [row[-1] for row in rows]


def fit(kind, examples, ridge, clip_hours):
    if kind == "median":
        terms, weights = ((),), [median(example.actual for example in examples)]
    else:
        terms = LINEAR_TERMS if kind == "linear" else QUADRATIC_TERMS
        columns = list(zip(*(
            [math.prod(values[name] for name in term) for term in terms]
            for values in (scaled(example.features) for example in examples)
        )))
        matrix = [[math.fsum(a * b for a, b in zip(left, right))
                   for right in columns] for left in columns]
        if kind == "quadratic":
            for index in range(1, len(terms)):
                matrix[index][index] += ridge * len(examples)
        target = [example.actual for example in examples]
        weights = solve(matrix, [math.fsum(a * b for a, b in zip(column, target))
                                 for column in columns])
    return {
        "format": "generic", "kind": kind, "clip_hours": clip_hours, "radius_hours": 0.0,
        "scales": dict(zip(FEATURES, SCALES)),
        "terms": [{"factors": list(term), "weight": weight} for term, weight in zip(terms, weights)],
    }


def calibrate(spec, examples, level):
    predictor = Predictor(spec)
    residuals = [abs(example.actual - predictor.predict(example.features))
                 for example in examples]
    rank = min(len(residuals), math.ceil((len(residuals) + 1) * level))
    return dict(spec, radius_hours=sorted(residuals)[rank - 1])


def compile_spec(spec):
    return {
        "format": "compiled", "kind": spec["kind"], "clip_hours": spec["clip_hours"],
        "radius_hours": spec["radius_hours"],
        "weights": [term["weight"] * math.prod(spec["scales"][name] for name in term["factors"])
                    for term in spec["terms"]],
    }


class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self.lower, self.upper = spec["clip_hours"]
        self.radius = spec["radius_hours"]
        self.score = self._generic if spec["format"] == "generic" else self._compiled

    def _generic(self, features):
        values = {name: features[name] * scale for name, scale in self.spec["scales"].items()}
        return math.fsum(term["weight"] * math.prod(values[name] for name in term["factors"])
                         for term in self.spec["terms"])

    def _compiled(self, features):
        weights = self.spec["weights"]
        if len(weights) == 1:
            return weights[0]
        distance = features["distance_km"]
        load = features["warehouse_load"]
        rain = features["rain"]
        score = weights[0] + weights[1] * distance + weights[2] * load + weights[3] * rain
        if len(weights) == 4:
            return score
        return (score + weights[4] * distance * load + weights[5] * distance * rain
                + weights[6] * load * rain + weights[7] * distance * distance
                + weights[8] * load * load)

    def predict(self, features):
        return min(self.upper, max(self.lower, self.score(features)))

    def band(self, estimate):
        return max(self.lower, estimate - self.radius), min(self.upper, estimate + self.radius)
