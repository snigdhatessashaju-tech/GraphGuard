"""Join labels to features and fit train-only imputation and scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_gnn.data.schema import (
    ILLICIT_CODES,
    LICIT_CODES,
    PUBLISHER_FEATURE_CAVEAT,
    UNKNOWN_CODES,
    UNLABELLED_SENTINEL,
    feature_groups,
)
from fraud_gnn.data.validate import normalise_class_code


@dataclass
class PreparedTables:
    """One row per transaction, in feature-file order."""

    tx_id: np.ndarray
    time_step: np.ndarray
    labels: np.ndarray
    labelled: np.ndarray
    features: pd.DataFrame
    feature_names: list[str]
    feature_groups: dict[str, list[str]] | None

    @property
    def frame(self) -> pd.DataFrame:
        """Feature columns plus id and time, for preprocessor fitting."""
        return self.features


@dataclass
class TabularPreprocessor:
    """Median imputation, train-constant column drops, and a standardiser.

    ``fit`` may be called only with the rows of the current training partition.
    Logistic regression uses the scaled matrix. Random Forest uses the imputed
    matrix without scaling. Both use the same kept columns.
    """

    feature_names_in_: list[str] | None = None
    feature_names_out_: list[str] | None = None
    medians_: np.ndarray | None = None
    means_: np.ndarray | None = None
    scales_: np.ndarray | None = None
    n_rows_fit_: int | None = None

    def fit(self, features: pd.DataFrame, feature_names: list[str]) -> TabularPreprocessor:
        """Fit statistics on ``features`` rows. Callers must pass training rows only."""
        if len(features) == 0:
            raise ValueError("Cannot fit preprocessing on zero rows.")
        data = features.loc[:, feature_names].apply(pd.to_numeric, errors="raise")
        medians = data.median(axis=0, skipna=True)
        missing_median = medians.index[medians.isna()].tolist()
        if missing_median:
            raise ValueError(
                "These training columns have no observed values to impute from: "
                f"{missing_median[:10]}"
            )
        filled = data.fillna(medians)
        keep = [
            name
            for name in feature_names
            if int(filled[name].nunique(dropna=False)) > 1
        ]
        if not keep:
            raise ValueError("Every training feature column is constant.")
        kept = filled.loc[:, keep].to_numpy(dtype=np.float64)
        scales = kept.std(axis=0, ddof=0)
        scales = np.where(scales == 0, 1.0, scales)
        self.feature_names_in_ = list(feature_names)
        self.feature_names_out_ = keep
        self.medians_ = medians.loc[keep].to_numpy(dtype=np.float64)
        self.means_ = kept.mean(axis=0)
        self.scales_ = scales
        self.n_rows_fit_ = int(len(features))
        return self

    def transform_tree(self, features: pd.DataFrame) -> np.ndarray:
        """Impute and drop train-constant columns. Do not scale."""
        return self._filled(features)

    def transform_linear(self, features: pd.DataFrame) -> np.ndarray:
        """Impute, drop train-constant columns, then standardise with train statistics."""
        filled = self._filled(features)
        return (filled - self.means_) / self.scales_

    def dropped_columns(self) -> list[str]:
        """Columns present at fit time and removed because they were constant on train."""
        if self.feature_names_in_ is None or self.feature_names_out_ is None:
            return []
        kept = set(self.feature_names_out_)
        return [name for name in self.feature_names_in_ if name not in kept]

    def _filled(self, features: pd.DataFrame) -> np.ndarray:
        if self.feature_names_out_ is None or self.medians_ is None:
            raise RuntimeError("TabularPreprocessor.transform called before fit.")
        data = features.loc[:, self.feature_names_out_].apply(pd.to_numeric, errors="raise")
        filled = data.fillna(dict(zip(self.feature_names_out_, self.medians_, strict=True)))
        return filled.to_numpy(dtype=np.float64)


def map_labels(class_raw: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Map illicit to 1, licit to 0, and unknown to the unlabelled sentinel.

    The boolean mask is true only for supervised rows. Unknown rows stay in the
    frame so later graph construction can use them as context, and they stay out
    of loss and metrics.
    """
    codes = class_raw.map(normalise_class_code)
    labels = np.full(len(codes), UNLABELLED_SENTINEL, dtype=np.int8)
    illicit = codes.isin(ILLICIT_CODES).to_numpy()
    licit = codes.isin(LICIT_CODES).to_numpy()
    unknown = codes.isin(UNKNOWN_CODES).to_numpy()
    if not np.all(illicit | licit | unknown):
        raise ValueError("Label mapping left a class code unmapped.")
    labels[licit] = 0
    labels[illicit] = 1
    return labels, illicit | licit


def prepare_tables(features: pd.DataFrame, classes: pd.DataFrame) -> PreparedTables:
    """Inner-join classes onto features by transaction id and map the binary target."""
    if features["tx_id"].duplicated().any() or classes["tx_id"].duplicated().any():
        raise ValueError("Cannot join tables that contain duplicate transaction ids.")
    indexed = classes.set_index("tx_id")
    missing = ~features["tx_id"].isin(indexed.index)
    extra = ~indexed.index.isin(features["tx_id"])
    if missing.any() or extra.any():
        raise ValueError(
            "Feature and class ids are not the same set. "
            f"Missing labels: {int(missing.sum())}. Extra labels: {int(extra.sum())}."
        )
    aligned = indexed.loc[features["tx_id"].to_numpy()]
    labels, labelled = map_labels(aligned["class_raw"])
    feature_names = [column for column in features.columns if column not in {"tx_id", "time_step"}]
    return PreparedTables(
        tx_id=features["tx_id"].to_numpy(dtype=np.int64),
        time_step=features["time_step"].to_numpy(dtype=np.int64),
        labels=labels,
        labelled=labelled,
        features=features.loc[:, feature_names].reset_index(drop=True),
        feature_names=feature_names,
        feature_groups=feature_groups(feature_names),
    )


def feature_metadata(prepared: PreparedTables, preprocessor: TabularPreprocessor) -> dict[str, object]:
    """Describe the model matrix and the train-fitted column policy."""
    return {
        "excluded_from_model_features": ["tx_id", "class", "time_step"],
        "time_step_role": "Chronological split and per-period analysis only.",
        "n_input_features": len(prepared.feature_names),
        "n_features_after_train_constant_drop": len(preprocessor.feature_names_out_ or []),
        "dropped_constant_on_train": preprocessor.dropped_columns(),
        "n_rows_preprocessor_fit": preprocessor.n_rows_fit_,
        "feature_groups": prepared.feature_groups,
        "aggregated_features_note": (
            "Aggregated columns are precomputed dataset features. They already "
            "summarise one-hop neighbourhoods and are not the same as a GNN reading "
            "the raw edge list."
        ),
        "publisher_feature_caveat": PUBLISHER_FEATURE_CAVEAT if prepared.feature_groups else None,
        "imputation": "median, fit on the rows passed to TabularPreprocessor.fit",
        "scaling": "standardisation for logistic regression only, same fit rows",
    }
