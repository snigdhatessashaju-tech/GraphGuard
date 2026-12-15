"""Supported Elliptic file layout.

The layout below is the headerless features file used by PyTorch Geometric's
``EllipticBitcoinDataset`` and described by Weber et al. (2019) together with
the Elliptic dataset page. ``time_step`` is feature ``f1`` of the published 166
features. It is metadata for splitting, not a default model input. The other
165 columns are 93 local features (``f2``–``f94``) and 72 aggregated features
(``f95``–``f166``).
"""

from __future__ import annotations

FEATURE_FILE = "elliptic_txs_features.csv"
CLASS_FILE = "elliptic_txs_classes.csv"
EDGE_FILE = "elliptic_txs_edgelist.csv"
RAW_FILES = (FEATURE_FILE, CLASS_FILE, EDGE_FILE)

# Publisher distribution used by torch_geometric.datasets.EllipticBitcoinDataset.
DOWNLOAD_BASE_URL = "https://data.pyg.org/datasets/elliptic"
DATASET_PAGE_URL = "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set"
PAPER_URL = "https://arxiv.org/abs/1908.02591"
DATASET_LICENCE = "CC BY-NC-ND 4.0"

LOCAL_FEATURE_COUNT = 94  # includes time_step as f1
AGGREGATED_FEATURE_COUNT = 72
PUBLISHED_FEATURE_COUNT = LOCAL_FEATURE_COUNT + AGGREGATED_FEATURE_COUNT  # 166
MODEL_FEATURE_COUNT = PUBLISHED_FEATURE_COUNT - 1  # time_step excluded

ILLICIT_CODES = {"1"}
LICIT_CODES = {"2"}
UNKNOWN_CODES = {"unknown"}
UNLABELLED_SENTINEL = -1

# Elliptic dataset page, known-issues note updated 9 December 2026.
# Indexes use the publisher's f1–f166 numbering, where f1 is time_step.
FUTURE_ADDRESS_FEATURES = tuple(f"f{index}" for index in range(23, 95))
FUTURE_FORWARD_FEATURES = tuple(f"f{index}" for index in range(131, 167))
PUBLISHER_FEATURE_CAVEAT = (
    "Elliptic's dataset page (known issues updated 9 December 2026) reports that "
    "address features f23–f94 summarise address history through dataset construction "
    "in 2019, and forward-neighbour features f131–f166 summarise later spending of "
    "outputs. Both can include information from after the transaction. Results that "
    "use the full published feature set are an upper bound on real-time detection, "
    "which is also how the 2019 paper used the data. This project keeps that default "
    "feature set and excludes only the transaction id, the label, and time_step."
)


class DatasetError(Exception):
    """Raised when Elliptic files are missing or do not match the supported layout."""


def model_feature_names(n_model_features: int) -> list[str]:
    """Name model columns ``f2``… so they line up with the published f1 = time step."""
    if n_model_features < 1:
        raise DatasetError(
            f"Expected at least one numeric feature column after time_step, got {n_model_features}"
        )
    return [f"f{index}" for index in range(2, n_model_features + 2)]


def feature_groups(feature_names: list[str]) -> dict[str, list[str]] | None:
    """Return local and aggregated names when the published 165-column layout is present.

    A different width is a valid load for tests and future files, but it is not a
    basis for guessing which columns are local or aggregated.
    """
    expected = model_feature_names(MODEL_FEATURE_COUNT)
    if feature_names != expected:
        return None
    return {
        "time_step": ["f1"],
        "local_excluding_time_step": [f"f{index}" for index in range(2, 95)],
        "aggregated": [f"f{index}" for index in range(95, 167)],
        "publisher_flagged_future_address": list(FUTURE_ADDRESS_FEATURES),
        "publisher_flagged_future_forward": list(FUTURE_FORWARD_FEATURES),
    }
