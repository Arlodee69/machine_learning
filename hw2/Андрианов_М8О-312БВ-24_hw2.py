from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def find_best_split(feature_vector, target_vector, *, min_samples_leaf=1):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)
    """
    feature = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    order = np.argsort(feature)
    sorted_feature = feature[order]
    sorted_target = target[order]
    left_size = np.flatnonzero(sorted_feature[:-1] < sorted_feature[1:]) + 1
    right_size = len(feature) - left_size
    valid = (left_size >= min_samples_leaf) & (right_size >= min_samples_leaf)
    left_size, right_size = left_size[valid], right_size[valid]
    if left_size.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower, upper = sorted_feature[left_size - 1], sorted_feature[left_size]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)

    class_counts = np.cumsum(sorted_target == sorted_target[0])
    left_class = class_counts[left_size - 1]
    right_class = class_counts[-1] - left_class
    left_impurity = left_class * (left_size - left_class) / left_size
    right_impurity = right_class * (right_size - right_class) / right_size
    ginis = -2 * (left_impurity + right_impurity) / len(feature)

    best = np.flatnonzero(ginis >= ginis.max() - 2 * np.finfo(float).eps)[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        positive_count = sub_y.sum()
        sample_count = len(sub_y)
        node["class"] = self.classes_[int(positive_count > sample_count - positive_count)]
        self._depth = max(self._depth, depth)

        if (
            positive_count in (0, sample_count)
            or (self.max_depth is not None and depth >= self.max_depth)
            or sample_count < self._min_samples_split
            or sample_count < 2 * self._min_samples_leaf
        ):
            node["type"] = "terminal"
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature, feature_type in enumerate(self.feature_types):
            values = sub_X[:, feature]
            if feature_type == "real":
                feature_vector = values.astype(float, copy=False)
            else:
                categories, codes = np.unique(values, return_inverse=True)
                counts = np.bincount(codes)
                rates = np.bincount(codes, weights=sub_y) / counts
                order = np.argsort(rates, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                feature_vector = ranks[codes]

            _, _, threshold, gini = find_best_split(
                feature_vector, sub_y, min_samples_leaf=self._min_samples_leaf
            )
            if threshold is None:
                continue
            if gini_best is None or gini > gini_best:
                feature_best = feature
                threshold_best = threshold
                gini_best = gini
                split = feature_vector < threshold
                if feature_type == "categorical":
                    categories_best = categories
                    categories_left = categories[ranks < threshold]

        if feature_best is None:
            node["type"] = "terminal"
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = frozenset(categories_left)
            node["known_categories"] = frozenset(categories_best)
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            value = x[feature]
            if self.feature_types[feature] == "real":
                go_left = float(value) < node["threshold"]
            else:
                if value not in node["known_categories"]:
                    return node["class"]
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    @staticmethod
    def _sample_limit(value, minimum, sample_count, name):
        if value is None:
            return minimum
        if isinstance(value, Integral):
            if value >= minimum:
                return value
        elif isinstance(value, Real) and 0 < value <= 1:
            return max(minimum, ceil(value * sample_count))
        raise ValueError(f"{name} must be an integer >= {minimum} or a fraction in (0, 1]")

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=None)
        if len(self.feature_types) != X.shape[1] or any(
            kind not in ("real", "categorical") for kind in self.feature_types
        ):
            raise ValueError("Specify one feature type ('real' or 'categorical') per column")
        if self.max_depth is not None and (not isinstance(self.max_depth, Integral) or self.max_depth < 1):
            raise ValueError("max_depth must be a positive integer or None")
        classes, y_encoded = np.unique(y, return_inverse=True)
        if classes.size > 2:
            raise ValueError("DecisionTree supports binary classification")

        self._min_samples_split = self._sample_limit(self.min_samples_split, 2, len(y), "min_samples_split")
        self._min_samples_leaf = self._sample_limit(self.min_samples_leaf, 1, len(y), "min_samples_leaf")
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._depth = 0
        self._fit_node(X, y_encoded, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)

    def get_depth(self):
        check_is_fitted(self, "classes_")
        return self._depth
