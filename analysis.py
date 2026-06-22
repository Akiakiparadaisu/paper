# eeg_meaning_lock_decoding_svm_haufe_group_cv_item_marker.py
# -*- coding: utf-8 -*-

import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt, iirnotch

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


# =====================================
# 設定
# =====================================

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

DATA_DIR = os.path.join(SCRIPT_DIR, "data")

OUT_DIR = os.path.join(
    SCRIPT_DIR,
    "decoding_results_meaning_lock_haufe_group_cv"
)

SFREQ = 1000

EEG_CHS = ["Fp1", "Fp2", "T7", "T8", "O1", "O2", "Fz", "Pz"]

EVENT_COL = "Software Marker"

KNOWN_EVENT = "meaning_lock_known"
PSEUDO_EVENT = "meaning_lock_pseudo"

TMIN = -0.2
TMAX = 0.8
BASELINE = (-0.2, 0.0)

BANDPASS = (0.5, 30.0)
NOTCH_FREQ = 50.0

REJECT_UV = 150.0

WINDOW_MS = 20
STEP_MS = 10

N_SPLITS = 5
RANDOM_STATE = 42

COV_REG = 1e-6

# =====================================
# Permutation test settings
# =====================================
# Final analysis should generally use 1000 or more permutations.
N_PERMUTATIONS = 1000
PERMUTATION_ALPHA = 0.05
PERMUTATION_RANDOM_STATE = 20260622
PERMUTATION_METRIC = "auc"
SAVE_FULL_NULL_DISTRIBUTION = True

# =====================================
# Additional paper-analysis settings
# =====================================
# Each input CSV is treated as one independent participant/session in the
# group-level analysis. If one participant has multiple CSV files, combine
# or label them appropriately before drawing participant-level conclusions.
N_GROUP_PERMUTATIONS = 5000
GROUP_ALPHA = 0.05
GROUP_RANDOM_STATE = 20260623

# Optional stimulus-definition file produced for the PsychoPy experiment.
STIMULUS_CSV_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "disambiguation_items.csv"),
    os.path.join(DATA_DIR, "disambiguation_items.csv")
]


# =====================================
# Group CV / marker association settings
# =====================================
# The experiment program sends markers in this order at each character onset:
#   char_onset_{category}
#   meaning_lock_{category}        only at the lock step
#   item{item_id}_s{step}_{category}
#
# Therefore, the item marker immediately after each meaning-lock marker is used
# as the Group CV identifier.
ITEM_MARKER_PATTERN = re.compile(
    r"item(?P<item_id>[^_]+)_s(?P<step>\d+)_(?P<category>known|pseudo)",
    flags=re.IGNORECASE
)

# Maximum sample distance searched around a meaning-lock marker.
# At 1000 Hz, 50 samples correspond to 50 ms.
MARKER_SEARCH_SAMPLES = 50

# The input experiment uses these item IDs for practice.
# Since no phase marker is sent to LSL, the first occurrence of each practice
# item is excluded. A later occurrence of the same item can remain as a main
# trial.
PRACTICE_ITEM_IDS = {"1", "31"}
EXCLUDE_FIRST_PRACTICE_OCCURRENCE = True

print("SCRIPT_DIR:", SCRIPT_DIR)
print("DATA_DIR:", DATA_DIR)
print("OUT_DIR:", OUT_DIR)
print("CODE_VERSION: svm_haufe_group_cv_item_marker_v6_paper_complete")
print("RUNNING_FILE:", os.path.abspath(__file__) if "__file__" in globals() else "<interactive>")

os.makedirs(OUT_DIR, exist_ok=True)


# =====================================
# 関数
# =====================================

def safe_name(path):
    name = os.path.splitext(os.path.basename(path))[0]
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return name


def read_cygnus_csv(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("Timestamp,"):
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(f"CSVヘッダーが見つかりません: {path}")

    return pd.read_csv(path, skiprows=header_idx)


def bandpass_filter(data, sfreq, l_freq, h_freq):
    nyq = sfreq / 2
    b, a = butter(
        N=4,
        Wn=[l_freq / nyq, h_freq / nyq],
        btype="band"
    )
    return filtfilt(b, a, data, axis=0)


def notch_filter(data, sfreq, freq):
    b, a = iirnotch(
        w0=freq,
        Q=30,
        fs=sfreq
    )
    return filtfilt(b, a, data, axis=0)


def marker_text(value):
    """Normalize one Software Marker cell to text."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def cell_has_marker(value, marker):
    """
    Return True when one marker cell contains the requested marker token.

    Equality is checked first. A boundary-aware search is also used because
    some recording software may concatenate multiple LSL markers in one cell.
    """
    text_value = marker_text(value)

    if text_value == marker:
        return True

    pattern = rf"(?<![A-Za-z0-9_]){re.escape(marker)}(?![A-Za-z0-9_])"
    return re.search(pattern, text_value) is not None


def get_event_indices(df, event_name):
    markers = df[EVENT_COL]
    mask = markers.apply(lambda value: cell_has_marker(value, event_name))
    return np.where(mask.to_numpy())[0]


def parse_item_marker(value):
    """
    Parse item{item_id}_s{step}_{known|pseudo} from a marker cell.
    """
    text_value = marker_text(value)
    match = ITEM_MARKER_PATTERN.search(text_value)

    if match is None:
        return None

    return {
        "item_id": match.group("item_id"),
        "step": int(match.group("step")),
        "category": match.group("category").lower(),
        "raw_marker": match.group(0)
    }


def find_item_marker_for_event(df, event_idx, expected_category):
    """
    Associate one meaning-lock event with its item marker.

    The experiment sends the item marker after meaning_lock, so forward
    positions are searched first. A short backward search is retained for
    recorder-specific ordering or sample alignment differences.
    """
    n_rows = len(df)
    expected_category = expected_category.lower()

    forward_end = min(
        n_rows,
        event_idx + MARKER_SEARCH_SAMPLES + 1
    )

    # Prefer the event row and following rows.
    for marker_idx in range(event_idx, forward_end):
        parsed = parse_item_marker(df.iloc[marker_idx][EVENT_COL])
        if parsed is not None and parsed["category"] == expected_category:
            parsed["marker_index"] = marker_idx
            parsed["sample_offset"] = marker_idx - event_idx
            return parsed

    backward_start = max(
        0,
        event_idx - MARKER_SEARCH_SAMPLES
    )

    # Fallback: search preceding rows, nearest first.
    for marker_idx in range(event_idx - 1, backward_start - 1, -1):
        parsed = parse_item_marker(df.iloc[marker_idx][EVENT_COL])
        if parsed is not None and parsed["category"] == expected_category:
            parsed["marker_index"] = marker_idx
            parsed["sample_offset"] = marker_idx - event_idx
            return parsed

    return None


def extract_meaning_lock_events(df):
    """
    Extract meaning-lock sample indices and item IDs from LSL markers.

    Returns
    -------
    event_table : pandas.DataFrame
        One row per detected meaning-lock event.
    """
    rows = []

    for category, event_name in (
        ("known", KNOWN_EVENT),
        ("pseudo", PSEUDO_EVENT)
    ):
        event_indices = get_event_indices(df, event_name)

        for event_idx in event_indices:
            parsed = find_item_marker_for_event(
                df=df,
                event_idx=int(event_idx),
                expected_category=category
            )

            if parsed is None:
                rows.append({
                    "event_index": int(event_idx),
                    "category": category,
                    "item_id": "",
                    "group": "",
                    "item_step": np.nan,
                    "item_marker_index": np.nan,
                    "marker_sample_offset": np.nan,
                    "raw_item_marker": "",
                    "mapping_status": "item_marker_not_found",
                    "excluded_as_practice": False
                })
                continue

            rows.append({
                "event_index": int(event_idx),
                "category": category,
                "item_id": str(parsed["item_id"]),
                "group": f"item{parsed['item_id']}",
                "item_step": int(parsed["step"]),
                "item_marker_index": int(parsed["marker_index"]),
                "marker_sample_offset": int(parsed["sample_offset"]),
                "raw_item_marker": parsed["raw_marker"],
                "mapping_status": "matched",
                "excluded_as_practice": False
            })

    event_table = pd.DataFrame(rows)

    if event_table.empty:
        raise ValueError(
            "meaning_lock_known / meaning_lock_pseudo markers were not found."
        )

    event_table = event_table.sort_values(
        "event_index"
    ).reset_index(drop=True)

    unmatched = event_table["mapping_status"] != "matched"
    if unmatched.any():
        bad_rows = event_table.loc[
            unmatched,
            ["event_index", "category", "mapping_status"]
        ]
        raise ValueError(
            "Some meaning-lock events could not be associated with item markers. "
            f"Examples: {bad_rows.head(10).to_dict('records')}. "
            "Increase MARKER_SEARCH_SAMPLES or inspect Software Marker."
        )

    if EXCLUDE_FIRST_PRACTICE_OCCURRENCE:
        for practice_item_id in PRACTICE_ITEM_IDS:
            candidate_indices = event_table.index[
                event_table["item_id"] == str(practice_item_id)
            ].tolist()

            if candidate_indices:
                event_table.loc[
                    candidate_indices[0],
                    "excluded_as_practice"
                ] = True

    return event_table


def make_epochs(
    data,
    event_indices,
    event_groups,
    sfreq,
    tmin,
    tmax,
    baseline,
    reject_uv
):
    pre = int(abs(tmin) * sfreq)
    post = int(tmax * sfreq)
    n_times = pre + post

    if len(event_indices) != len(event_groups):
        raise ValueError("event_indices と event_groups の長さが一致しません。")

    epochs = []
    accepted_groups = []

    rejected_edge = 0
    rejected_artifact = 0

    for idx, group_id in zip(event_indices, event_groups):
        start = idx - pre
        end = idx + post

        if start < 0 or end > len(data):
            rejected_edge += 1
            continue

        ep = data[start:end, :].copy()
        times_ep = (np.arange(start, end) - idx) / sfreq

        b0, b1 = baseline
        bmask = (times_ep >= b0) & (times_ep < b1)

        if bmask.sum() == 0:
            rejected_edge += 1
            continue

        base = ep[bmask, :].mean(axis=0)
        ep = ep - base

        if np.max(np.abs(ep)) > reject_uv:
            rejected_artifact += 1
            continue

        epochs.append(ep)
        accepted_groups.append(group_id)

    if len(epochs) == 0:
        epochs = np.empty((0, n_times, data.shape[1]))
    else:
        epochs = np.array(epochs)

    info = {
        "accepted": len(epochs),
        "rejected_edge": rejected_edge,
        "rejected_artifact": rejected_artifact,
        "total_events": len(event_indices)
    }

    return epochs, np.asarray(accepted_groups, dtype=str), info


def get_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=10000,
            random_state=RANDOM_STATE
        ))
    ])


def compute_haufe_pattern(model, X_train, n_window, n_ch):
    """
    Haufe transformation.

    SVM decision function:
        f(x) = w^T x + b

    Haufe pattern:
        a = Sigma_x w

    ここでは StandardScaler 後の特徴空間で共分散を計算する。
    そのため、SVMのcoef_と同じスケール空間でHaufe変換する。
    """

    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]

    X_train_scaled = scaler.transform(X_train)

    w = clf.coef_[0]

    sigma_x = np.cov(
        X_train_scaled,
        rowvar=False
    )

    sigma_x = sigma_x + COV_REG * np.eye(sigma_x.shape[0])

    haufe = sigma_x @ w

    haufe_2d = haufe.reshape(n_window, n_ch)

    signed_haufe_ch = haufe_2d.mean(axis=0)
    abs_haufe_ch = np.abs(haufe_2d).mean(axis=0)

    return signed_haufe_ch, abs_haufe_ch


def decode_one_time_window_with_weights_and_haufe(
    X_all,
    y,
    groups,
    center_idx,
    half_window_samples,
    cv
):
    groups = np.asarray(groups, dtype=str)

    if len(groups) != len(y):
        raise ValueError(
            "groups and y must have the same number of trials: "
            f"len(groups)={len(groups)}, len(y)={len(y)}"
        )

    start = center_idx - half_window_samples
    end = center_idx + half_window_samples

    if start < 0 or end > X_all.shape[1]:
        return np.nan, np.nan, np.nan, None, None, None, None

    X = X_all[:, start:end, :]
    n_window = X.shape[1]
    n_ch = X.shape[2]

    X = X.reshape(X.shape[0], -1)

    y_true_all = []
    y_pred_all = []
    score_all = []

    fold_signed_weights = []
    fold_abs_weights = []
    fold_signed_haufe = []
    fold_abs_haufe = []

    for train_idx, test_idx in cv.split(X, y, groups=groups):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise RuntimeError(
                "Group leakage detected: "
                f"{sorted(overlap)}"
            )

        model = get_model()
        model.fit(X[train_idx], y[train_idx])

        pred = model.predict(X[test_idx])
        score = model.decision_function(X[test_idx])

        y_true_all.extend(y[test_idx])
        y_pred_all.extend(pred)
        score_all.extend(score)

        clf = model.named_steps["clf"]
        coef = clf.coef_[0]

        coef_2d = coef.reshape(n_window, n_ch)

        signed_ch_weight = coef_2d.mean(axis=0)
        abs_ch_weight = np.abs(coef_2d).mean(axis=0)

        signed_haufe_ch, abs_haufe_ch = compute_haufe_pattern(
            model=model,
            X_train=X[train_idx],
            n_window=n_window,
            n_ch=n_ch
        )

        fold_signed_weights.append(signed_ch_weight)
        fold_abs_weights.append(abs_ch_weight)
        fold_signed_haufe.append(signed_haufe_ch)
        fold_abs_haufe.append(abs_haufe_ch)

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    score_all = np.array(score_all)

    acc = accuracy_score(y_true_all, y_pred_all)
    bal_acc = balanced_accuracy_score(y_true_all, y_pred_all)

    try:
        auc = roc_auc_score(y_true_all, score_all)
    except Exception:
        auc = np.nan

    mean_signed_weights = np.mean(fold_signed_weights, axis=0)
    mean_abs_weights = np.mean(fold_abs_weights, axis=0)
    mean_signed_haufe = np.mean(fold_signed_haufe, axis=0)
    mean_abs_haufe = np.mean(fold_abs_haufe, axis=0)

    return (
        acc,
        bal_acc,
        auc,
        mean_signed_weights,
        mean_abs_weights,
        mean_signed_haufe,
        mean_abs_haufe
    )


def plot_channel_heatmap(
    weight_df,
    value_col,
    channel_order,
    out_dir,
    png_name,
    colorbar_label,
    title,
    order_csv_name
):
    pivot_df = (
        weight_df
        .pivot(
            index="channel",
            columns="time_ms",
            values=value_col
        )
        .reindex(index=channel_order)
        .sort_index(axis=1)
    )

    missing = [ch for ch in channel_order if ch not in pivot_df.index]
    if len(missing) > 0:
        raise ValueError(f"ヒートマップ用のチャンネルが不足しています: {missing}")

    time_values = pivot_df.columns.values.astype(float)

    if len(time_values) == 0:
        raise ValueError("ヒートマップ用の時間軸が空です。")

    if len(time_values) >= 2:
        time_step = np.median(np.diff(time_values))
    else:
        time_step = STEP_MS

    x_edges = np.concatenate([
        [time_values[0] - time_step / 2],
        (time_values[:-1] + time_values[1:]) / 2,
        [time_values[-1] + time_step / 2]
    ])

    y_edges = np.arange(len(channel_order) + 1)
    y_centers = np.arange(len(channel_order)) + 0.5

    fig, ax = plt.subplots(figsize=(12, 5))

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        pivot_df.values,
        shading="flat"
    )

    ax.set_yticks(y_centers)
    ax.set_yticklabels(channel_order)
    ax.set_ylim(len(channel_order), 0)

    ax.axvline(0, linestyle="--")

    fig.colorbar(mesh, ax=ax, label=colorbar_label)
    ax.set_xlabel("Time from meaning lock (ms)")
    ax.set_ylabel("Channel")
    ax.set_title(title)

    fig.tight_layout()

    png_path = os.path.join(out_dir, png_name)

    if os.path.exists(png_path):
        os.remove(png_path)

    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    order_df = pd.DataFrame({
        "plot_row_from_top": np.arange(len(channel_order)),
        "channel": channel_order
    })

    order_df.to_csv(
        os.path.join(out_dir, order_csv_name),
        index=False,
        encoding="utf-8-sig"
    )

    print("Saved heatmap:", png_path)

    return pivot_df



def natural_group_sort_key(group_name):
    """
    Sort group names naturally, e.g. item2 before item10.
    """
    parts = re.split(r"(\d+)", str(group_name))
    return [
        int(part) if part.isdigit() else part.lower()
        for part in parts
    ]


def plot_group_cv_assignments(
    fold_assignment_df,
    out_dir,
    file_label
):
    """
    Visualize Group CV assignments.

    Output 1:
        group_cv_fold_assignment_heatmap.png
        Rows are folds, columns are item groups.
        0 = train, 1 = test.

    Output 2:
        group_cv_fold_group_counts.png
        Number of unique train/test groups in each fold.

    Output 3:
        group_cv_fold_class_counts.png
        Number of known/pseudo trials in each fold and set.
    """
    required_cols = {
        "fold",
        "set",
        "trial_index",
        "label",
        "group"
    }

    missing = required_cols.difference(fold_assignment_df.columns)
    if missing:
        raise ValueError(
            "Group CV plot input is missing columns: "
            f"{sorted(missing)}"
        )

    plot_df = fold_assignment_df.copy()
    plot_df["fold"] = pd.to_numeric(
        plot_df["fold"],
        errors="raise"
    ).astype(int)

    groups_order = sorted(
        plot_df["group"].astype(str).unique(),
        key=natural_group_sort_key
    )
    folds_order = sorted(plot_df["fold"].unique())

    # =====================================
    # Assignment heatmap: train=0, test=1
    # =====================================
    assignment = np.full(
        (len(folds_order), len(groups_order)),
        np.nan
    )

    fold_to_row = {
        fold: row_i
        for row_i, fold in enumerate(folds_order)
    }
    group_to_col = {
        group: col_i
        for col_i, group in enumerate(groups_order)
    }

    for (fold, group), sub in plot_df.groupby(
        ["fold", "group"],
        sort=False
    ):
        sets = set(sub["set"].astype(str))

        if sets == {"train"}:
            value = 0
        elif sets == {"test"}:
            value = 1
        else:
            raise RuntimeError(
                "One group appears in both train and test within "
                f"fold {fold}: {group}"
            )

        assignment[
            fold_to_row[int(fold)],
            group_to_col[str(group)]
        ] = value

    fig_width = max(12, 0.28 * len(groups_order))
    fig_height = max(4.5, 0.75 * len(folds_order))

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height)
    )

    image = ax.imshow(
        assignment,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(np.arange(len(groups_order)))
    ax.set_xticklabels(
        groups_order,
        rotation=90,
        fontsize=8
    )

    ax.set_yticks(np.arange(len(folds_order)))
    ax.set_yticklabels(
        [f"Fold {fold}" for fold in folds_order]
    )

    ax.set_xlabel("Item group")
    ax.set_ylabel("Cross-validation fold")
    ax.set_title(
        f"Group CV assignments: {file_label}\n"
        "Train = 0, Test = 1"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        ticks=[0, 1]
    )
    colorbar.ax.set_yticklabels(
        ["Train", "Test"]
    )
    colorbar.set_label("Assignment")

    fig.tight_layout()
    heatmap_path = os.path.join(
        out_dir,
        "group_cv_fold_assignment_heatmap.png"
    )
    fig.savefig(
        heatmap_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    # =====================================
    # Unique group counts by fold
    # =====================================
    group_count_df = (
        plot_df
        .drop_duplicates(["fold", "set", "group"])
        .groupby(["fold", "set"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=folds_order)
    )

    for set_name in ("train", "test"):
        if set_name not in group_count_df.columns:
            group_count_df[set_name] = 0

    group_count_df = group_count_df[
        ["train", "test"]
    ]

    x = np.arange(len(group_count_df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        group_count_df["train"].to_numpy(),
        width,
        label="Train groups"
    )
    ax.bar(
        x + width / 2,
        group_count_df["test"].to_numpy(),
        width,
        label="Test groups"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Fold {fold}" for fold in group_count_df.index]
    )
    ax.set_xlabel("Cross-validation fold")
    ax.set_ylabel("Number of unique groups")
    ax.set_title(
        f"Unique groups in each fold: {file_label}"
    )
    ax.legend()
    fig.tight_layout()

    group_count_path = os.path.join(
        out_dir,
        "group_cv_fold_group_counts.png"
    )
    fig.savefig(
        group_count_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    group_count_df.reset_index().to_csv(
        os.path.join(
            out_dir,
            "group_cv_fold_group_counts.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # =====================================
    # Trial counts by class and set
    # =====================================
    class_count_df = (
        plot_df
        .assign(
            condition=np.where(
                plot_df["label"].astype(int) == 1,
                "known",
                "pseudo"
            )
        )
        .groupby(["fold", "set", "condition"])
        .size()
        .rename("n_trials")
        .reset_index()
    )

    combinations = [
        ("train", "known"),
        ("train", "pseudo"),
        ("test", "known"),
        ("test", "pseudo")
    ]

    x = np.arange(len(folds_order))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10, 5))

    for offset_i, (set_name, condition) in enumerate(combinations):
        values = []

        for fold in folds_order:
            mask = (
                (class_count_df["fold"] == fold)
                &
                (class_count_df["set"] == set_name)
                &
                (class_count_df["condition"] == condition)
            )

            if mask.any():
                value = int(
                    class_count_df.loc[
                        mask,
                        "n_trials"
                    ].iloc[0]
                )
            else:
                value = 0

            values.append(value)

        offset = (
            offset_i - (len(combinations) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            values,
            width,
            label=f"{set_name.capitalize()} {condition}"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Fold {fold}" for fold in folds_order]
    )
    ax.set_xlabel("Cross-validation fold")
    ax.set_ylabel("Number of trials")
    ax.set_title(
        f"Class balance in each fold: {file_label}"
    )
    ax.legend(ncol=2)
    fig.tight_layout()

    class_count_path = os.path.join(
        out_dir,
        "group_cv_fold_class_counts.png"
    )
    fig.savefig(
        class_count_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    class_count_df.to_csv(
        os.path.join(
            out_dir,
            "group_cv_fold_class_counts.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    print("Saved Group CV heatmap:", heatmap_path)
    print("Saved Group CV group counts:", group_count_path)
    print("Saved Group CV class counts:", class_count_path)




def validate_group_labels(y, groups):
    """Confirm that every item group has exactly one class label."""
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=str)

    group_labels = {}

    for group in np.unique(groups):
        labels = np.unique(y[groups == group])

        if len(labels) != 1:
            raise ValueError(
                f"Group {group} contains multiple labels: {labels.tolist()}"
            )

        group_labels[group] = int(labels[0])

    return group_labels


def permute_labels_by_group(y, groups, rng):
    """
    Shuffle known/pseudo labels across item groups.

    Every trial belonging to the same item receives the same permuted label.
    The total numbers of known and pseudo groups are preserved.
    """
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=str)

    group_labels = validate_group_labels(y, groups)
    unique_groups = np.array(
        sorted(group_labels.keys()),
        dtype=str
    )
    labels = np.array(
        [group_labels[group] for group in unique_groups],
        dtype=int
    )

    permuted_labels = rng.permutation(labels)
    label_map = dict(zip(unique_groups, permuted_labels))

    return np.array(
        [label_map[group] for group in groups],
        dtype=int
    )


def decode_metric_curve(
    X_all,
    y,
    groups,
    center_indices,
    half_window_samples,
    split_indices,
    metric_name
):
    """Compute a time-resolved score curve without Haufe calculations."""
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=str)

    curve = np.full(
        len(center_indices),
        np.nan,
        dtype=float
    )

    for time_i, center_idx in enumerate(center_indices):
        start = center_idx - half_window_samples
        end = center_idx + half_window_samples

        X = X_all[:, start:end, :]
        X = X.reshape(X.shape[0], -1)

        y_true_all = []
        y_pred_all = []
        score_all = []

        valid = True

        for train_idx, test_idx in split_indices:
            y_train = y[train_idx]
            y_test = y[test_idx]

            if len(np.unique(y_train)) < 2:
                valid = False
                break

            model = get_model()
            model.fit(X[train_idx], y_train)

            y_pred_all.extend(model.predict(X[test_idx]))
            score_all.extend(model.decision_function(X[test_idx]))
            y_true_all.extend(y_test)

        if not valid:
            continue

        y_true_all = np.asarray(y_true_all)
        y_pred_all = np.asarray(y_pred_all)
        score_all = np.asarray(score_all)

        if metric_name == "auc":
            if len(np.unique(y_true_all)) < 2:
                continue
            curve[time_i] = roc_auc_score(
                y_true_all,
                score_all
            )
        elif metric_name == "balanced_accuracy":
            curve[time_i] = balanced_accuracy_score(
                y_true_all,
                y_pred_all
            )
        elif metric_name == "accuracy":
            curve[time_i] = accuracy_score(
                y_true_all,
                y_pred_all
            )
        else:
            raise ValueError(
                "PERMUTATION_METRIC must be 'auc', "
                "'balanced_accuracy', or 'accuracy'."
            )

    return curve


def find_contiguous_clusters(mask):
    """Return inclusive index ranges of contiguous True values."""
    mask = np.asarray(mask, dtype=bool)
    clusters = []
    start = None

    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            clusters.append((start, idx - 1))
            start = None

    if start is not None:
        clusters.append((start, len(mask) - 1))

    return clusters


def run_group_permutation_test(
    X_all,
    y,
    groups,
    center_indices,
    center_times_ms,
    half_window_samples,
    split_indices,
    observed_curve,
    out_dir,
    file_label
):
    """
    Group-level label permutation test.

    The same item is never split across labels. Outputs pointwise p-values,
    max-statistic FWER correction, and cluster-mass FWER correction.
    """
    rng = np.random.default_rng(PERMUTATION_RANDOM_STATE)

    observed_curve = np.asarray(
        observed_curve,
        dtype=float
    )

    null_curves = np.full(
        (N_PERMUTATIONS, len(center_indices)),
        np.nan,
        dtype=float
    )

    print(
        f"Permutation test: metric={PERMUTATION_METRIC}, "
        f"n={N_PERMUTATIONS}"
    )

    for perm_i in range(N_PERMUTATIONS):
        y_perm = permute_labels_by_group(
            y=y,
            groups=groups,
            rng=rng
        )

        null_curves[perm_i] = decode_metric_curve(
            X_all=X_all,
            y=y_perm,
            groups=groups,
            center_indices=center_indices,
            half_window_samples=half_window_samples,
            split_indices=split_indices,
            metric_name=PERMUTATION_METRIC
        )

        if (
            perm_i == 0
            or (perm_i + 1) % 50 == 0
            or perm_i + 1 == N_PERMUTATIONS
        ):
            print(
                f"Permutation progress: "
                f"{perm_i + 1}/{N_PERMUTATIONS}"
            )

    valid_rows = np.any(
        np.isfinite(null_curves),
        axis=1
    )
    null_curves = null_curves[valid_rows]

    if len(null_curves) == 0:
        raise RuntimeError(
            "No valid permutations. Reduce N_SPLITS or "
            "inspect group/class balance."
        )

    n_valid = len(null_curves)

    pointwise_p = np.full(
        len(center_indices),
        np.nan
    )

    for time_i in range(len(center_indices)):
        null_values = null_curves[:, time_i]
        null_values = null_values[np.isfinite(null_values)]

        if (
            len(null_values) == 0
            or not np.isfinite(observed_curve[time_i])
        ):
            continue

        pointwise_p[time_i] = (
            1
            + np.sum(
                null_values >= observed_curve[time_i]
            )
        ) / (
            len(null_values) + 1
        )

    null_max = np.nanmax(
        null_curves,
        axis=1
    )

    max_stat_p = np.full(
        len(center_indices),
        np.nan
    )

    for time_i, observed in enumerate(observed_curve):
        if not np.isfinite(observed):
            continue

        max_stat_p[time_i] = (
            1
            + np.sum(null_max >= observed)
        ) / (
            len(null_max) + 1
        )

    threshold = np.nanquantile(
        null_curves,
        1.0 - PERMUTATION_ALPHA,
        axis=0
    )

    observed_mask = (
        np.isfinite(observed_curve)
        & np.isfinite(threshold)
        & (observed_curve > threshold)
    )

    observed_clusters = find_contiguous_clusters(
        observed_mask
    )

    cluster_rows = []

    for cluster_id, (start_i, end_i) in enumerate(
        observed_clusters,
        start=1
    ):
        mass = np.nansum(
            observed_curve[start_i:end_i + 1]
            - threshold[start_i:end_i + 1]
        )

        cluster_rows.append({
            "cluster_id": cluster_id,
            "start_index": start_i,
            "end_index": end_i,
            "start_time_ms": center_times_ms[start_i],
            "end_time_ms": center_times_ms[end_i],
            "n_time_points": end_i - start_i + 1,
            "cluster_mass": mass
        })

    null_max_cluster_mass = np.zeros(
        n_valid,
        dtype=float
    )

    for perm_i, perm_curve in enumerate(null_curves):
        perm_mask = (
            np.isfinite(perm_curve)
            & np.isfinite(threshold)
            & (perm_curve > threshold)
        )

        perm_clusters = find_contiguous_clusters(
            perm_mask
        )

        if not perm_clusters:
            continue

        masses = [
            np.nansum(
                perm_curve[start_i:end_i + 1]
                - threshold[start_i:end_i + 1]
            )
            for start_i, end_i in perm_clusters
        ]

        null_max_cluster_mass[perm_i] = max(masses)

    cluster_p_by_time = np.full(
        len(center_indices),
        np.nan
    )
    cluster_significant = np.zeros(
        len(center_indices),
        dtype=bool
    )

    for row in cluster_rows:
        cluster_p = (
            1
            + np.sum(
                null_max_cluster_mass
                >= row["cluster_mass"]
            )
        ) / (
            n_valid + 1
        )

        row["cluster_p_fwer"] = cluster_p
        row["significant_alpha"] = (
            cluster_p < PERMUTATION_ALPHA
        )

        start_i = int(row["start_index"])
        end_i = int(row["end_index"])

        cluster_p_by_time[
            start_i:end_i + 1
        ] = cluster_p

        if row["significant_alpha"]:
            cluster_significant[
                start_i:end_i + 1
            ] = True

    cluster_df = pd.DataFrame(cluster_rows)

    if cluster_df.empty:
        cluster_df = pd.DataFrame(columns=[
            "cluster_id",
            "start_index",
            "end_index",
            "start_time_ms",
            "end_time_ms",
            "n_time_points",
            "cluster_mass",
            "cluster_p_fwer",
            "significant_alpha"
        ])

    result_df = pd.DataFrame({
        "time_ms": center_times_ms,
        "observed_score": observed_curve,
        "null_mean": np.nanmean(
            null_curves,
            axis=0
        ),
        "null_std": np.nanstd(
            null_curves,
            axis=0,
            ddof=1
        ),
        "cluster_forming_threshold": threshold,
        "pointwise_p": pointwise_p,
        "pointwise_significant":
            pointwise_p < PERMUTATION_ALPHA,
        "max_stat_p_fwer": max_stat_p,
        "max_stat_significant":
            max_stat_p < PERMUTATION_ALPHA,
        "cluster_p_fwer": cluster_p_by_time,
        "cluster_significant": cluster_significant
    })

    result_df.to_csv(
        os.path.join(
            out_dir,
            "group_permutation_test_time_resolved.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    cluster_df.to_csv(
        os.path.join(
            out_dir,
            "group_permutation_test_clusters.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame({
        "null_max_score": null_max,
        "null_max_cluster_mass":
            null_max_cluster_mass
    }).to_csv(
        os.path.join(
            out_dir,
            "group_permutation_test_null_max_statistics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    if SAVE_FULL_NULL_DISTRIBUTION:
        null_df = pd.DataFrame(
            null_curves,
            columns=[
                f"time_{time_ms:.3f}_ms"
                for time_ms in center_times_ms
            ]
        )
        null_df.insert(
            0,
            "permutation",
            np.arange(1, len(null_df) + 1)
        )
        null_df.to_csv(
            os.path.join(
                out_dir,
                "group_permutation_test_full_null_distribution.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        center_times_ms,
        observed_curve,
        label=f"Observed {PERMUTATION_METRIC.upper()}"
    )
    ax.plot(
        center_times_ms,
        np.nanmean(null_curves, axis=0),
        linestyle="--",
        label="Permutation mean"
    )
    ax.plot(
        center_times_ms,
        threshold,
        linestyle=":",
        label="Pointwise null threshold"
    )

    ax.axhline(
        0.5,
        linestyle="--",
        label="Chance = 0.5"
    )
    ax.axvline(0, linestyle="--")

    for row in cluster_rows:
        if row["significant_alpha"]:
            ax.axvspan(
                row["start_time_ms"],
                row["end_time_ms"],
                alpha=0.2
            )

    ax.set_xlabel("Time from meaning lock (ms)")
    ax.set_ylabel(PERMUTATION_METRIC.upper())
    ax.set_title(
        f"Group permutation test: {file_label}\n"
        f"Shaded intervals: cluster-corrected "
        f"p < {PERMUTATION_ALPHA}"
    )
    ax.legend()
    fig.tight_layout()

    significance_path = os.path.join(
        out_dir,
        "group_permutation_test_significance.png"
    )
    fig.savefig(
        significance_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        center_times_ms,
        pointwise_p,
        label="Pointwise p"
    )
    ax.plot(
        center_times_ms,
        max_stat_p,
        label="Max-stat FWER p"
    )
    ax.axhline(
        PERMUTATION_ALPHA,
        linestyle="--",
        label=f"alpha = {PERMUTATION_ALPHA}"
    )
    ax.axvline(0, linestyle="--")

    ax.set_xlabel("Time from meaning lock (ms)")
    ax.set_ylabel("p-value")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Permutation p-values: {file_label}"
    )
    ax.legend()
    fig.tight_layout()

    pvalue_path = os.path.join(
        out_dir,
        "group_permutation_test_pvalues.png"
    )
    fig.savefig(
        pvalue_path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(
        "Saved permutation significance plot:",
        significance_path
    )
    print(
        "Saved permutation p-value plot:",
        pvalue_path
    )

    n_significant_clusters = int(
        cluster_df.get(
            "significant_alpha",
            pd.Series(dtype=bool)
        ).sum()
    )

    return {
        "n_valid_permutations": n_valid,
        "n_significant_clusters":
            n_significant_clusters,
        "minimum_pointwise_p":
            np.nanmin(pointwise_p),
        "minimum_max_stat_p_fwer":
            np.nanmin(max_stat_p)
    }




def save_erp_outputs(
    epochs_known,
    epochs_pseudo,
    times,
    out_dir,
    file_label
):
    """
    Save condition ERPs, condition difference, waveform plots, and a
    channel-by-time difference heatmap.
    """
    known_mean = np.mean(epochs_known, axis=0)
    pseudo_mean = np.mean(epochs_pseudo, axis=0)
    difference = known_mean - pseudo_mean

    rows = []

    for ch_i, ch in enumerate(EEG_CHS):
        for time_i, time_s in enumerate(times):
            rows.append({
                "time_ms": time_s * 1000,
                "channel": ch,
                "known_mean": known_mean[time_i, ch_i],
                "pseudo_mean": pseudo_mean[time_i, ch_i],
                "known_minus_pseudo": difference[time_i, ch_i]
            })

    erp_df = pd.DataFrame(rows)
    erp_df.to_csv(
        os.path.join(out_dir, "erp_known_vs_pseudo.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(13, 12),
        sharex=True
    )
    axes = axes.ravel()

    for ch_i, ch in enumerate(EEG_CHS):
        ax = axes[ch_i]
        ax.plot(
            times * 1000,
            known_mean[:, ch_i],
            label="Known"
        )
        ax.plot(
            times * 1000,
            pseudo_mean[:, ch_i],
            label="Pseudo"
        )
        ax.axvline(0, linestyle="--")
        ax.axhline(0, linewidth=0.8)
        ax.set_title(ch)
        ax.set_ylabel("Amplitude")
        if ch_i >= 6:
            ax.set_xlabel("Time from meaning lock (ms)")

    axes[0].legend()
    fig.suptitle(
        f"ERP known vs pseudo: {file_label}"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(
        os.path.join(out_dir, "erp_known_vs_pseudo.png"),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    time_ms = times * 1000
    if len(time_ms) >= 2:
        dt = np.median(np.diff(time_ms))
    else:
        dt = 1.0

    x_edges = np.concatenate([
        [time_ms[0] - dt / 2],
        (time_ms[:-1] + time_ms[1:]) / 2,
        [time_ms[-1] + dt / 2]
    ])
    y_edges = np.arange(len(EEG_CHS) + 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        difference.T,
        shading="flat"
    )
    ax.set_yticks(np.arange(len(EEG_CHS)) + 0.5)
    ax.set_yticklabels(EEG_CHS)
    ax.set_ylim(len(EEG_CHS), 0)
    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Time from meaning lock (ms)")
    ax.set_ylabel("Channel")
    ax.set_title(
        f"ERP difference (known - pseudo): {file_label}"
    )
    fig.colorbar(
        mesh,
        ax=ax,
        label="Known - pseudo amplitude"
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, "erp_difference_heatmap.png"),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    return erp_df


def compute_haufe_fold_stability(
    X_all,
    y,
    groups,
    center_indices,
    center_times_ms,
    half_window_samples,
    split_indices,
    out_dir,
    file_label
):
    """
    Save fold-wise signed Haufe patterns and their pairwise spatial
    correlations at each time window.
    """
    fold_pattern_rows = []
    stability_rows = []

    for time_i, (center_idx, time_ms) in enumerate(
        zip(center_indices, center_times_ms)
    ):
        start = center_idx - half_window_samples
        end = center_idx + half_window_samples

        X = X_all[:, start:end, :]
        n_window = X.shape[1]
        n_ch = X.shape[2]
        X_flat = X.reshape(X.shape[0], -1)

        fold_patterns = []

        for fold_i, (train_idx, test_idx) in enumerate(
            split_indices,
            start=1
        ):
            model = get_model()
            model.fit(
                X_flat[train_idx],
                y[train_idx]
            )

            signed_haufe, abs_haufe = compute_haufe_pattern(
                model=model,
                X_train=X_flat[train_idx],
                n_window=n_window,
                n_ch=n_ch
            )

            fold_patterns.append(signed_haufe)

            for ch_i, ch in enumerate(EEG_CHS):
                fold_pattern_rows.append({
                    "time_ms": time_ms,
                    "fold": fold_i,
                    "channel": ch,
                    "signed_haufe": signed_haufe[ch_i],
                    "abs_haufe": abs_haufe[ch_i]
                })

        pairwise_r = []

        for i in range(len(fold_patterns)):
            for j in range(i + 1, len(fold_patterns)):
                a = np.asarray(fold_patterns[i], dtype=float)
                b = np.asarray(fold_patterns[j], dtype=float)

                if (
                    np.std(a) == 0
                    or np.std(b) == 0
                ):
                    r = np.nan
                else:
                    r = np.corrcoef(a, b)[0, 1]

                pairwise_r.append(r)

        stability_rows.append({
            "time_ms": time_ms,
            "mean_pairwise_correlation": np.nanmean(pairwise_r),
            "median_pairwise_correlation": np.nanmedian(pairwise_r),
            "min_pairwise_correlation": np.nanmin(pairwise_r),
            "max_pairwise_correlation": np.nanmax(pairwise_r),
            "n_fold_pairs": len(pairwise_r)
        })

    fold_df = pd.DataFrame(fold_pattern_rows)
    stability_df = pd.DataFrame(stability_rows)

    fold_df.to_csv(
        os.path.join(out_dir, "haufe_fold_patterns.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    stability_df.to_csv(
        os.path.join(out_dir, "haufe_fold_stability.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        stability_df["time_ms"],
        stability_df["mean_pairwise_correlation"],
        label="Mean fold-pair correlation"
    )
    ax.axhline(0, linestyle="--")
    ax.axvline(0, linestyle="--")
    ax.set_xlabel("Time from meaning lock (ms)")
    ax.set_ylabel("Pattern correlation")
    ax.set_title(
        f"Haufe fold stability: {file_label}"
    )
    ax.set_ylim(-1, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, "haufe_fold_stability.png"),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    return fold_df, stability_df


def save_significant_cluster_haufe_summaries(
    weight_df,
    cluster_csv_path,
    out_dir,
    file_label
):
    """
    Average Haufe patterns inside cluster-corrected significant decoding
    intervals.
    """
    if not os.path.isfile(cluster_csv_path):
        return pd.DataFrame()

    cluster_df = pd.read_csv(cluster_csv_path)

    if (
        cluster_df.empty
        or "significant_alpha" not in cluster_df.columns
    ):
        return pd.DataFrame()

    significant = cluster_df[
        cluster_df["significant_alpha"].astype(str).str.lower()
        .isin(["true", "1"])
    ].copy()

    summary_rows = []

    for _, cluster in significant.iterrows():
        cluster_id = int(cluster["cluster_id"])
        start_ms = float(cluster["start_time_ms"])
        end_ms = float(cluster["end_time_ms"])

        mask = (
            (weight_df["time_ms"] >= start_ms)
            &
            (weight_df["time_ms"] <= end_ms)
        )

        sub = weight_df.loc[mask]

        if sub.empty:
            continue

        summary = (
            sub
            .groupby("channel")
            .agg(
                mean_signed_haufe=(
                    "haufe_pattern",
                    "mean"
                ),
                mean_abs_haufe=(
                    "abs_haufe_pattern",
                    "mean"
                ),
                mean_signed_weight=(
                    "signed_weight",
                    "mean"
                ),
                mean_abs_weight=(
                    "abs_weight",
                    "mean"
                )
            )
            .reindex(EEG_CHS)
            .reset_index()
        )

        summary.insert(0, "cluster_id", cluster_id)
        summary.insert(1, "start_time_ms", start_ms)
        summary.insert(2, "end_time_ms", end_ms)
        summary.insert(
            3,
            "cluster_p_fwer",
            cluster["cluster_p_fwer"]
        )

        summary_rows.append(summary)

        x = np.arange(len(EEG_CHS))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            x,
            summary["mean_signed_haufe"]
        )
        ax.axhline(0, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(EEG_CHS)
        ax.set_xlabel("Channel")
        ax.set_ylabel("Mean signed Haufe pattern")
        ax.set_title(
            f"Significant cluster {cluster_id}: "
            f"{start_ms:.0f}-{end_ms:.0f} ms\n"
            f"{file_label}"
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                out_dir,
                f"significant_cluster_{cluster_id}_haufe_barplot.png"
            ),
            dpi=200,
            bbox_inches="tight"
        )
        plt.close(fig)

    if not summary_rows:
        summary_df = pd.DataFrame()
    else:
        summary_df = pd.concat(
            summary_rows,
            ignore_index=True
        )

    summary_df.to_csv(
        os.path.join(
            out_dir,
            "significant_cluster_haufe_summary.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    return summary_df


def _sign_flip_null(
    subject_curves,
    rng,
    n_permutations
):
    """
    Generate participant-level sign-flip null curves for scores minus chance.
    """
    n_subjects, n_times = subject_curves.shape
    null_curves = np.empty(
        (n_permutations, n_times),
        dtype=float
    )

    for perm_i in range(n_permutations):
        signs = rng.choice(
            [-1.0, 1.0],
            size=n_subjects
        )
        null_curves[perm_i] = np.mean(
            subject_curves * signs[:, None],
            axis=0
        )

    return null_curves


def run_group_level_analysis(out_dir):
    """
    Aggregate per-file results. Each successfully processed CSV is treated as
    one independent analysis unit.
    """
    participant_dirs = []

    for child in sorted(os.listdir(out_dir)):
        child_path = os.path.join(out_dir, child)

        if not os.path.isdir(child_path):
            continue

        decode_path = os.path.join(
            child_path,
            "time_resolved_decoding_group_cv.csv"
        )
        haufe_path = os.path.join(
            child_path,
            "svm_weights_and_haufe_by_time.csv"
        )

        if (
            os.path.isfile(decode_path)
            and os.path.isfile(haufe_path)
        ):
            participant_dirs.append(
                (child, child_path)
            )

    if len(participant_dirs) < 2:
        print(
            "Group-level analysis skipped: at least two "
            "successful files are required."
        )
        return None

    decode_frames = []
    haufe_frames = []

    for participant_id, participant_dir in participant_dirs:
        decode_df = pd.read_csv(
            os.path.join(
                participant_dir,
                "time_resolved_decoding_group_cv.csv"
            )
        )
        decode_df["participant"] = participant_id
        decode_frames.append(decode_df)

        haufe_df = pd.read_csv(
            os.path.join(
                participant_dir,
                "svm_weights_and_haufe_by_time.csv"
            )
        )
        haufe_df["participant"] = participant_id
        haufe_frames.append(haufe_df)

    all_decode = pd.concat(
        decode_frames,
        ignore_index=True
    )
    all_haufe = pd.concat(
        haufe_frames,
        ignore_index=True
    )

    all_decode.to_csv(
        os.path.join(
            out_dir,
            "group_all_participant_decoding.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    group_decode = (
        all_decode
        .groupby("time_ms")
        .agg(
            n_participants=("participant", "nunique"),
            mean_accuracy=("accuracy", "mean"),
            sem_accuracy=(
                "accuracy",
                lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
            ),
            mean_balanced_accuracy=(
                "balanced_accuracy",
                "mean"
            ),
            sem_balanced_accuracy=(
                "balanced_accuracy",
                lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
            ),
            mean_auc=("auc", "mean"),
            sem_auc=(
                "auc",
                lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
            )
        )
        .reset_index()
    )

    # Align subjects and times for participant-level inference.
    auc_pivot = (
        all_decode
        .pivot(
            index="participant",
            columns="time_ms",
            values="auc"
        )
        .sort_index(axis=1)
    )

    time_values = auc_pivot.columns.to_numpy(dtype=float)
    subject_effects = auc_pivot.to_numpy(dtype=float) - 0.5

    valid_subjects = np.all(
        np.isfinite(subject_effects),
        axis=1
    )
    subject_effects = subject_effects[valid_subjects]

    rng = np.random.default_rng(
        GROUP_RANDOM_STATE
    )

    null_curves = _sign_flip_null(
        subject_curves=subject_effects,
        rng=rng,
        n_permutations=N_GROUP_PERMUTATIONS
    )

    observed = np.mean(
        subject_effects,
        axis=0
    )

    threshold = np.quantile(
        null_curves,
        1.0 - GROUP_ALPHA,
        axis=0
    )

    pointwise_p = np.array([
        (
            1
            + np.sum(null_curves[:, i] >= observed[i])
        ) / (
            N_GROUP_PERMUTATIONS + 1
        )
        for i in range(len(time_values))
    ])

    null_max = np.max(
        null_curves,
        axis=1
    )
    max_stat_p = np.array([
        (
            1
            + np.sum(null_max >= observed[i])
        ) / (
            N_GROUP_PERMUTATIONS + 1
        )
        for i in range(len(time_values))
    ])

    observed_clusters = find_contiguous_clusters(
        observed > threshold
    )

    null_max_cluster_mass = np.zeros(
        N_GROUP_PERMUTATIONS,
        dtype=float
    )

    for perm_i, curve in enumerate(null_curves):
        clusters = find_contiguous_clusters(
            curve > threshold
        )

        if clusters:
            null_max_cluster_mass[perm_i] = max(
                np.sum(
                    curve[start:end + 1]
                    - threshold[start:end + 1]
                )
                for start, end in clusters
            )

    cluster_rows = []
    cluster_p_by_time = np.full(
        len(time_values),
        np.nan
    )
    cluster_significant = np.zeros(
        len(time_values),
        dtype=bool
    )

    for cluster_id, (start, end) in enumerate(
        observed_clusters,
        start=1
    ):
        mass = np.sum(
            observed[start:end + 1]
            - threshold[start:end + 1]
        )
        p_value = (
            1
            + np.sum(
                null_max_cluster_mass >= mass
            )
        ) / (
            N_GROUP_PERMUTATIONS + 1
        )

        cluster_rows.append({
            "cluster_id": cluster_id,
            "start_time_ms": time_values[start],
            "end_time_ms": time_values[end],
            "n_time_points": end - start + 1,
            "cluster_mass": mass,
            "cluster_p_fwer": p_value,
            "significant_alpha": p_value < GROUP_ALPHA
        })

        cluster_p_by_time[start:end + 1] = p_value

        if p_value < GROUP_ALPHA:
            cluster_significant[start:end + 1] = True

    inference_df = pd.DataFrame({
        "time_ms": time_values,
        "mean_auc_minus_chance": observed,
        "pointwise_p": pointwise_p,
        "max_stat_p_fwer": max_stat_p,
        "cluster_forming_threshold_minus_chance": threshold,
        "cluster_p_fwer": cluster_p_by_time,
        "cluster_significant": cluster_significant
    })

    group_decode = group_decode.merge(
        inference_df,
        on="time_ms",
        how="left"
    )

    group_decode.to_csv(
        os.path.join(
            out_dir,
            "group_mean_decoding.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(cluster_rows).to_csv(
        os.path.join(
            out_dir,
            "group_decoding_clusters.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        group_decode["time_ms"],
        group_decode["mean_auc"],
        label="Mean AUC"
    )
    ax.fill_between(
        group_decode["time_ms"],
        group_decode["mean_auc"]
        - group_decode["sem_auc"],
        group_decode["mean_auc"]
        + group_decode["sem_auc"],
        alpha=0.2,
        label="SEM"
    )
    ax.axhline(0.5, linestyle="--")
    ax.axvline(0, linestyle="--")

    for row in cluster_rows:
        if row["significant_alpha"]:
            ax.axvspan(
                row["start_time_ms"],
                row["end_time_ms"],
                alpha=0.2
            )

    ax.set_xlabel("Time from meaning lock (ms)")
    ax.set_ylabel("AUC")
    ax.set_title(
        "Group-level time-resolved decoding\n"
        f"N = {subject_effects.shape[0]} files"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(
            out_dir,
            "group_decoding_significance.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Group Haufe mean and SEM.
    group_haufe = (
        all_haufe
        .groupby(["time_ms", "channel"])
        .agg(
            n_participants=("participant", "nunique"),
            mean_signed_haufe=("haufe_pattern", "mean"),
            sem_signed_haufe=(
                "haufe_pattern",
                lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
            ),
            mean_abs_haufe=("abs_haufe_pattern", "mean"),
            sem_abs_haufe=(
                "abs_haufe_pattern",
                lambda x: np.std(x, ddof=1) / np.sqrt(len(x))
            )
        )
        .reset_index()
    )

    group_haufe.to_csv(
        os.path.join(
            out_dir,
            "group_mean_haufe_pattern.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    plot_channel_heatmap(
        weight_df=group_haufe.rename(
            columns={
                "mean_signed_haufe": "group_signed_haufe"
            }
        ),
        value_col="group_signed_haufe",
        channel_order=EEG_CHS,
        out_dir=out_dir,
        png_name="group_mean_haufe_pattern.png",
        colorbar_label="Mean signed Haufe pattern",
        title="Group mean signed Haufe pattern",
        order_csv_name="group_haufe_channel_order_check.csv"
    )

    return {
        "n_group_units": subject_effects.shape[0]
    }


def save_stimulus_characteristics(out_dir):
    """
    Analyze structural stimulus variables available in
    disambiguation_items.csv. Corpus frequency is not inferred.
    """
    stimulus_path = None

    for candidate in STIMULUS_CSV_CANDIDATES:
        if os.path.isfile(candidate):
            stimulus_path = candidate
            break

    if stimulus_path is None:
        print(
            "Stimulus characteristics skipped: "
            "disambiguation_items.csv was not found."
        )
        return None

    df = pd.read_csv(
        stimulus_path,
        encoding="utf-8-sig"
    )

    required = {
        "item_id",
        "step",
        "char",
        "stim_category",
        "target_word",
        "lock_step"
    }

    missing = required.difference(df.columns)

    if missing:
        print(
            "Stimulus characteristics skipped; missing columns:",
            sorted(missing)
        )
        return None

    item_df = (
        df
        .groupby("item_id")
        .agg(
            condition=("stim_category", "first"),
            target_word=("target_word", "first"),
            n_characters=("step", "max"),
            lock_step=("lock_step", "first")
        )
        .reset_index()
    )

    item_df["characters_before_lock"] = (
        item_df["lock_step"] - 1
    )
    item_df["characters_after_lock"] = (
        item_df["n_characters"]
        - item_df["lock_step"]
    )
    item_df["lock_relative_position"] = (
        item_df["lock_step"]
        / item_df["n_characters"]
    )

    item_df.to_csv(
        os.path.join(
            out_dir,
            "stimulus_characteristics_items.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    summary = (
        item_df
        .groupby("condition")
        .agg(
            n_items=("item_id", "count"),
            mean_n_characters=("n_characters", "mean"),
            sd_n_characters=("n_characters", "std"),
            mean_lock_step=("lock_step", "mean"),
            sd_lock_step=("lock_step", "std"),
            mean_characters_before_lock=(
                "characters_before_lock",
                "mean"
            ),
            mean_characters_after_lock=(
                "characters_after_lock",
                "mean"
            ),
            mean_lock_relative_position=(
                "lock_relative_position",
                "mean"
            )
        )
        .reset_index()
    )

    summary.to_csv(
        os.path.join(
            out_dir,
            "stimulus_characteristics_summary.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    plot_long = item_df.melt(
        id_vars=["item_id", "condition"],
        value_vars=[
            "n_characters",
            "lock_step",
            "characters_before_lock",
            "characters_after_lock"
        ],
        var_name="measure",
        value_name="value"
    )

    measures = plot_long["measure"].unique()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8)
    )
    axes = axes.ravel()

    for ax, measure in zip(axes, measures):
        sub = plot_long[
            plot_long["measure"] == measure
        ]
        conditions = sorted(
            sub["condition"].unique()
        )
        values = [
            sub.loc[
                sub["condition"] == condition,
                "value"
            ].to_numpy()
            for condition in conditions
        ]
        ax.boxplot(
            values,
            labels=conditions
        )
        ax.set_title(measure)
        ax.set_xlabel("Condition")
        ax.set_ylabel("Value")

    fig.suptitle(
        "Stimulus structural characteristics"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        os.path.join(
            out_dir,
            "stimulus_characteristics_comparison.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

    return summary



def run_decoding_for_one_file(
    X_all,
    y,
    groups,
    times,
    out_dir,
    file_label,
    epochs_known,
    epochs_pseudo
):
    if np.sum(y == 1) < 2 or np.sum(y == 0) < 2:
        raise ValueError(
            "known/pseudo の有効epoch数が少なすぎます。"
            "それぞれ2以上必要です。"
        )

    save_erp_outputs(
        epochs_known=epochs_known,
        epochs_pseudo=epochs_pseudo,
        times=times,
        out_dir=out_dir,
        file_label=file_label
    )

    half_window_samples = int((WINDOW_MS / 1000 * SFREQ) / 2)
    step_samples = int(STEP_MS / 1000 * SFREQ)

    center_indices = np.arange(
        half_window_samples,
        X_all.shape[1] - half_window_samples,
        step_samples
    )

    center_times_ms = times[center_indices] * 1000

    groups = np.asarray(groups, dtype=str)

    if len(groups) != len(y):
        raise ValueError("groups と y の長さが一致しません。")

    # 各クラスに含まれるユニーク単語数を基準にfold数を決める。
    unique_groups_per_class = {
        int(label): len(np.unique(groups[y == label]))
        for label in np.unique(y)
    }

    min_group_count = min(unique_groups_per_class.values())
    n_splits = min(N_SPLITS, min_group_count)

    if n_splits < 2:
        raise ValueError(
            "Group CVに必要な単語数が足りません。"
            "各条件に最低2種類以上の単語が必要です。"
            f" 条件別ユニーク単語数: {unique_groups_per_class}"
        )

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # 全時間窓で同じ分割を使う。
    split_indices = list(cv.split(X_all, y, groups=groups))

    # 分割内容とgroup leakageの有無を保存する。
    fold_rows = []

    for fold_i, (train_idx, test_idx) in enumerate(split_indices, start=1):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise RuntimeError(
                f"Fold {fold_i}でGroup leakageが発生しました: "
                f"{sorted(overlap)}"
            )

        for idx in train_idx:
            fold_rows.append({
                "fold": fold_i,
                "set": "train",
                "trial_index": int(idx),
                "label": int(y[idx]),
                "group": groups[idx]
            })

        for idx in test_idx:
            fold_rows.append({
                "fold": fold_i,
                "set": "test",
                "trial_index": int(idx),
                "label": int(y[idx]),
                "group": groups[idx]
            })

    fold_assignment_df = pd.DataFrame(fold_rows)

    fold_assignment_df.to_csv(
        os.path.join(out_dir, "group_cv_fold_assignments.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    plot_group_cv_assignments(
        fold_assignment_df=fold_assignment_df,
        out_dir=out_dir,
        file_label=file_label
    )

    class FixedGroupCV:
        def __init__(self, splits):
            self.splits = splits

        def split(self, X, y=None, groups=None):
            for train_idx, test_idx in self.splits:
                yield train_idx, test_idx

    cv = FixedGroupCV(split_indices)

    compute_haufe_fold_stability(
        X_all=X_all,
        y=y,
        groups=groups,
        center_indices=center_indices,
        center_times_ms=center_times_ms,
        half_window_samples=half_window_samples,
        split_indices=split_indices,
        out_dir=out_dir,
        file_label=file_label
    )

    rows = []
    weight_rows = []

    for center_idx, center_time_ms in zip(center_indices, center_times_ms):
        (
            acc,
            bal_acc,
            auc,
            signed_w,
            abs_w,
            signed_haufe,
            abs_haufe
        ) = decode_one_time_window_with_weights_and_haufe(
            X_all=X_all,
            y=y,
            groups=groups,
            center_idx=center_idx,
            half_window_samples=half_window_samples,
            cv=cv
        )

        rows.append({
            "time_ms": center_time_ms,
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "auc": auc
        })

        if signed_w is not None:
            for ch_i, ch in enumerate(EEG_CHS):
                weight_rows.append({
                    "time_ms": center_time_ms,
                    "channel": ch,
                    "signed_weight": signed_w[ch_i],
                    "abs_weight": abs_w[ch_i],
                    "haufe_pattern": signed_haufe[ch_i],
                    "abs_haufe_pattern": abs_haufe[ch_i]
                })

    decode_df = pd.DataFrame(rows)
    weight_df = pd.DataFrame(weight_rows)

    decode_df.to_csv(
        os.path.join(out_dir, "time_resolved_decoding_group_cv.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    weight_df.to_csv(
        os.path.join(out_dir, "svm_weights_and_haufe_by_time.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    if PERMUTATION_METRIC not in decode_df.columns:
        raise ValueError(
            f"Permutation metric column not found: "
            f"{PERMUTATION_METRIC}"
        )

    permutation_summary = run_group_permutation_test(
        X_all=X_all,
        y=y,
        groups=groups,
        center_indices=center_indices,
        center_times_ms=center_times_ms,
        half_window_samples=half_window_samples,
        split_indices=split_indices,
        observed_curve=decode_df[
            PERMUTATION_METRIC
        ].to_numpy(dtype=float),
        out_dir=out_dir,
        file_label=file_label
    )

    save_significant_cluster_haufe_summaries(
        weight_df=weight_df,
        cluster_csv_path=os.path.join(
            out_dir,
            "group_permutation_test_clusters.csv"
        ),
        out_dir=out_dir,
        file_label=file_label
    )

    best_idx = decode_df["balanced_accuracy"].idxmax()
    best_row = decode_df.loc[best_idx]

    post_mask = (
        (decode_df["time_ms"] >= 200)
        &
        (decode_df["time_ms"] <= 600)
    )

    post_mean_bal_acc = decode_df.loc[
        post_mask,
        "balanced_accuracy"
    ].mean()

    importance_summary = (
        weight_df
        .groupby("channel")
        .agg(
            mean_abs_weight=("abs_weight", "mean"),
            mean_abs_haufe=("abs_haufe_pattern", "mean")
        )
        .reset_index()
        .sort_values("mean_abs_haufe", ascending=False)
    )

    importance_summary.to_csv(
        os.path.join(out_dir, "svm_haufe_channel_importance_summary.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # =====================================
    # Accuracy
    # =====================================

    plt.figure(figsize=(10, 6))

    plt.plot(
        decode_df["time_ms"],
        decode_df["accuracy"],
        label="Accuracy"
    )

    plt.plot(
        decode_df["time_ms"],
        decode_df["balanced_accuracy"],
        label="Balanced accuracy"
    )

    plt.axhline(0.5, linestyle="--", label="Chance = 0.5")
    plt.axvline(0, linestyle="--")

    plt.xlabel("Time from meaning lock (ms)")
    plt.ylabel("Decoding score")
    plt.title(f"Time-resolved SVM decoding: {file_label}")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(out_dir, "time_resolved_decoding_accuracy.png"),
        dpi=200
    )

    plt.close()

    # =====================================
    # AUC
    # =====================================

    plt.figure(figsize=(10, 6))

    plt.plot(
        decode_df["time_ms"],
        decode_df["auc"],
        label="AUC"
    )

    plt.axhline(0.5, linestyle="--", label="Chance = 0.5")
    plt.axvline(0, linestyle="--")

    plt.xlabel("Time from meaning lock (ms)")
    plt.ylabel("AUC")
    plt.title(f"Time-resolved SVM decoding AUC: {file_label}")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(out_dir, "time_resolved_decoding_auc.png"),
        dpi=200
    )

    plt.close()

    channel_order = EEG_CHS

    # =====================================
    # SVM weight heatmaps
    # =====================================

    plot_channel_heatmap(
        weight_df=weight_df,
        value_col="abs_weight",
        channel_order=channel_order,
        out_dir=out_dir,
        png_name="svm_channel_weight_abs_heatmap.png",
        colorbar_label="Mean absolute SVM weight",
        title=f"SVM channel importance by time: {file_label}",
        order_csv_name="heatmap_abs_weight_channel_order_check.csv"
    )

    plot_channel_heatmap(
        weight_df=weight_df,
        value_col="signed_weight",
        channel_order=channel_order,
        out_dir=out_dir,
        png_name="svm_channel_weight_signed_heatmap.png",
        colorbar_label="Mean signed SVM weight",
        title=f"Signed SVM weights by time: {file_label}",
        order_csv_name="heatmap_signed_weight_channel_order_check.csv"
    )

    # =====================================
    # Haufe pattern heatmaps
    # =====================================

    plot_channel_heatmap(
        weight_df=weight_df,
        value_col="abs_haufe_pattern",
        channel_order=channel_order,
        out_dir=out_dir,
        png_name="haufe_pattern_abs_heatmap.png",
        colorbar_label="Mean absolute Haufe pattern",
        title=f"Haufe channel pattern by time: {file_label}",
        order_csv_name="heatmap_abs_haufe_channel_order_check.csv"
    )

    plot_channel_heatmap(
        weight_df=weight_df,
        value_col="haufe_pattern",
        channel_order=channel_order,
        out_dir=out_dir,
        png_name="haufe_pattern_signed_heatmap.png",
        colorbar_label="Mean signed Haufe pattern",
        title=f"Signed Haufe patterns by time: {file_label}",
        order_csv_name="heatmap_signed_haufe_channel_order_check.csv"
    )

    # =====================================
    # Bar plot: weight vs Haufe
    # =====================================

    plt.figure(figsize=(9, 5))

    x = np.arange(len(importance_summary))
    width = 0.35

    plt.bar(
        x - width / 2,
        importance_summary["mean_abs_weight"],
        width,
        label="SVM weight"
    )

    plt.bar(
        x + width / 2,
        importance_summary["mean_abs_haufe"],
        width,
        label="Haufe pattern"
    )

    plt.xticks(
        x,
        importance_summary["channel"]
    )

    plt.xlabel("Channel")
    plt.ylabel("Mean absolute value")
    plt.title(f"SVM weight vs Haufe pattern: {file_label}")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(out_dir, "svm_weight_vs_haufe_channel_summary.png"),
        dpi=200
    )

    plt.close()

    # =====================================
    # Channel-wise decoding
    # =====================================

    channel_rows = []

    for ch_i, ch in enumerate(EEG_CHS):
        X_ch = X_all[:, :, [ch_i]]

        for center_idx, center_time_ms in zip(center_indices, center_times_ms):
            (
                acc,
                bal_acc,
                auc,
                _,
                _,
                _,
                _
            ) = decode_one_time_window_with_weights_and_haufe(
                X_all=X_ch,
                y=y,
                groups=groups,
                center_idx=center_idx,
                half_window_samples=half_window_samples,
                cv=cv
            )

            channel_rows.append({
                "channel": ch,
                "time_ms": center_time_ms,
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "auc": auc
            })

    channel_decode_df = pd.DataFrame(channel_rows)

    channel_decode_df.to_csv(
        os.path.join(out_dir, "time_resolved_decoding_by_channel.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(10, 6))

    for ch in EEG_CHS:
        sub = channel_decode_df[channel_decode_df["channel"] == ch]

        plt.plot(
            sub["time_ms"],
            sub["balanced_accuracy"],
            label=ch
        )

    plt.axhline(0.5, linestyle="--", label="Chance = 0.5")
    plt.axvline(0, linestyle="--")

    plt.xlabel("Time from meaning lock (ms)")
    plt.ylabel("Balanced accuracy")
    plt.title(f"Channel-wise time-resolved decoding: {file_label}")
    plt.legend(ncol=2)
    plt.tight_layout()

    plt.savefig(
        os.path.join(out_dir, "time_resolved_decoding_by_channel.png"),
        dpi=200
    )

    plt.close()

    result_summary = {
        "best_time_ms": best_row["time_ms"],
        "best_accuracy": best_row["accuracy"],
        "best_balanced_accuracy": best_row["balanced_accuracy"],
        "best_auc": best_row["auc"],
        "mean_balanced_accuracy_200_600_ms": post_mean_bal_acc,
        "n_splits": n_splits,
        "n_unique_groups": len(np.unique(groups)),
        "n_unique_groups_known": len(np.unique(groups[y == 1])),
        "n_unique_groups_pseudo": len(np.unique(groups[y == 0])),
        "n_valid_permutations": permutation_summary[
            "n_valid_permutations"
        ],
        "n_significant_clusters": permutation_summary[
            "n_significant_clusters"
        ],
        "minimum_pointwise_p": permutation_summary[
            "minimum_pointwise_p"
        ],
        "minimum_max_stat_p_fwer": permutation_summary[
            "minimum_max_stat_p_fwer"
        ]
    }

    return result_summary


# =====================================
# CSV読み込み
# =====================================

csv_files = sorted(
    glob.glob(
        os.path.join(DATA_DIR, "**", "*.csv"),
        recursive=True
    )
)

print("Found CSV files:")
for f in csv_files:
    print(" -", f)

if len(csv_files) == 0:
    raise ValueError("dataフォルダにCSVがありません。")


# =====================================
# 各CSVごとに decoding
# =====================================

summary_rows = []

for file_i, csv_path in enumerate(csv_files):
    print("=" * 80)
    print("Processing:", csv_path)

    file_label = safe_name(csv_path)
    file_out_dir = os.path.join(OUT_DIR, file_label)
    os.makedirs(file_out_dir, exist_ok=True)

    try:
        df = read_cygnus_csv(csv_path)

        missing_cols = [
            c for c in EEG_CHS + [EVENT_COL]
            if c not in df.columns
        ]

        if len(missing_cols) > 0:
            raise ValueError(f"必要な列がありません: {missing_cols}")

        eeg_df = df[EEG_CHS].apply(
            pd.to_numeric,
            errors="coerce"
        )

        nan_count = eeg_df.isna().sum().sum()

        eeg = eeg_df.interpolate(
            limit_direction="both"
        ).values

        eeg = eeg - np.mean(
            eeg,
            axis=0,
            keepdims=True
        )

        eeg = notch_filter(eeg, SFREQ, NOTCH_FREQ)
        eeg = bandpass_filter(eeg, SFREQ, BANDPASS[0], BANDPASS[1])

        event_table = extract_meaning_lock_events(df)

        event_table.to_csv(
            os.path.join(file_out_dir, "meaning_lock_item_mapping.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        analysis_events = event_table.loc[
            ~event_table["excluded_as_practice"]
        ].copy()

        known_events = analysis_events.loc[
            analysis_events["category"] == "known"
        ]

        pseudo_events = analysis_events.loc[
            analysis_events["category"] == "pseudo"
        ]

        known_idx = known_events["event_index"].to_numpy(dtype=int)
        pseudo_idx = pseudo_events["event_index"].to_numpy(dtype=int)

        known_event_groups = known_events["group"].to_numpy(dtype=str)
        pseudo_event_groups = pseudo_events["group"].to_numpy(dtype=str)

        epochs_known, groups_known, info_known = make_epochs(
            eeg,
            known_idx,
            known_event_groups,
            SFREQ,
            TMIN,
            TMAX,
            BASELINE,
            REJECT_UV
        )

        epochs_pseudo, groups_pseudo, info_pseudo = make_epochs(
            eeg,
            pseudo_idx,
            pseudo_event_groups,
            SFREQ,
            TMIN,
            TMAX,
            BASELINE,
            REJECT_UV
        )

        print("known events:", len(known_idx))
        print("pseudo events:", len(pseudo_idx))
        print("known valid epochs:", len(epochs_known))
        print("pseudo valid epochs:", len(epochs_pseudo))

        input_summary = pd.DataFrame([{
            "csv_path": csv_path,
            "known_events": len(known_idx),
            "pseudo_events": len(pseudo_idx),
            "known_valid_epochs": len(epochs_known),
            "pseudo_valid_epochs": len(epochs_pseudo),
            "known_rejected_edge": info_known["rejected_edge"],
            "pseudo_rejected_edge": info_pseudo["rejected_edge"],
            "known_rejected_artifact": info_known["rejected_artifact"],
            "pseudo_rejected_artifact": info_pseudo["rejected_artifact"],
            "practice_events_excluded": int(
                event_table["excluded_as_practice"].sum()
            ),
            "max_abs_marker_sample_offset": int(
                event_table["marker_sample_offset"].abs().max()
            ),
            "nan_count_before_interpolation": nan_count
        }])

        input_summary.to_csv(
            os.path.join(file_out_dir, "decoding_input_summary.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        if len(epochs_known) == 0 or len(epochs_pseudo) == 0:
            raise ValueError(
                "known または pseudo の有効epochが0です。"
                "このCSVは decoding をスキップします。"
            )

        X_all = np.concatenate(
            [epochs_known, epochs_pseudo],
            axis=0
        )

        y = np.array(
            [1] * len(epochs_known)
            +
            [0] * len(epochs_pseudo)
        )

        groups = np.concatenate(
            [groups_known, groups_pseudo],
            axis=0
        )

        times = np.arange(
            int(TMIN * SFREQ),
            int(TMAX * SFREQ)
        ) / SFREQ

        print("X shape:", X_all.shape)
        print("known label count:", np.sum(y == 1))
        print("pseudo label count:", np.sum(y == 0))
        print("known unique words:", len(np.unique(groups[y == 1])))
        print("pseudo unique words:", len(np.unique(groups[y == 0])))

        decoding_summary = run_decoding_for_one_file(
            X_all=X_all,
            y=y,
            groups=groups,
            times=times,
            out_dir=file_out_dir,
            file_label=file_label,
            epochs_known=epochs_known,
            epochs_pseudo=epochs_pseudo
        )

        summary_rows.append({
            "csv_path": csv_path,
            "file_output_dir": file_out_dir,
            "known_events": len(known_idx),
            "pseudo_events": len(pseudo_idx),
            "known_valid_epochs": len(epochs_known),
            "pseudo_valid_epochs": len(epochs_pseudo),
            "known_rejected_artifact": info_known["rejected_artifact"],
            "pseudo_rejected_artifact": info_pseudo["rejected_artifact"],
            "nan_count_before_interpolation": nan_count,
            "best_time_ms": decoding_summary["best_time_ms"],
            "best_accuracy": decoding_summary["best_accuracy"],
            "best_balanced_accuracy": decoding_summary["best_balanced_accuracy"],
            "best_auc": decoding_summary["best_auc"],
            "mean_balanced_accuracy_200_600_ms": decoding_summary[
                "mean_balanced_accuracy_200_600_ms"
            ],
            "n_splits": decoding_summary["n_splits"],
            "n_unique_groups": decoding_summary["n_unique_groups"],
            "n_unique_groups_known": decoding_summary["n_unique_groups_known"],
            "n_unique_groups_pseudo": decoding_summary["n_unique_groups_pseudo"],
            "n_valid_permutations": decoding_summary["n_valid_permutations"],
            "n_significant_clusters": decoding_summary["n_significant_clusters"],
            "minimum_pointwise_p": decoding_summary["minimum_pointwise_p"],
            "minimum_max_stat_p_fwer": decoding_summary[
                "minimum_max_stat_p_fwer"
            ],
            "group_source": "item marker in Software Marker",
            "error": ""
        })

        print("保存先:", file_out_dir)
        print("Best time ms:", decoding_summary["best_time_ms"])
        print("Best balanced accuracy:", decoding_summary["best_balanced_accuracy"])
        print("Best AUC:", decoding_summary["best_auc"])

    except Exception as e:
        print("ERROR:", e)

        error_df = pd.DataFrame([{
            "csv_path": csv_path,
            "error": str(e)
        }])

        error_df.to_csv(
            os.path.join(file_out_dir, "error_log.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        summary_rows.append({
            "csv_path": csv_path,
            "file_output_dir": file_out_dir,
            "known_events": np.nan,
            "pseudo_events": np.nan,
            "known_valid_epochs": np.nan,
            "pseudo_valid_epochs": np.nan,
            "known_rejected_artifact": np.nan,
            "pseudo_rejected_artifact": np.nan,
            "nan_count_before_interpolation": np.nan,
            "best_time_ms": np.nan,
            "best_accuracy": np.nan,
            "best_balanced_accuracy": np.nan,
            "best_auc": np.nan,
            "mean_balanced_accuracy_200_600_ms": np.nan,
            "n_splits": np.nan,
            "n_unique_groups": np.nan,
            "n_unique_groups_known": np.nan,
            "n_unique_groups_pseudo": np.nan,
            "n_valid_permutations": np.nan,
            "n_significant_clusters": np.nan,
            "minimum_pointwise_p": np.nan,
            "minimum_max_stat_p_fwer": np.nan,
            "group_source": "",
            "error": str(e)
        })


# =====================================
# 全CSVのまとめ
# =====================================

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    os.path.join(OUT_DIR, "all_files_decoding_summary.csv"),
    index=False,
    encoding="utf-8-sig"
)

save_stimulus_characteristics(OUT_DIR)
run_group_level_analysis(OUT_DIR)

print("=" * 80)
print("解析完了")
print("全体保存先:", OUT_DIR)
print("全体 summary:")
print(os.path.join(OUT_DIR, "all_files_decoding_summary.csv"))
print("=" * 80)
print("各CSVごとの主な出力:")
print(" - decoding_input_summary.csv")
print(" - time_resolved_decoding_group_cv.csv")
print(" - group_cv_fold_assignments.csv")
print(" - group_cv_fold_assignment_heatmap.png")
print(" - group_cv_fold_group_counts.csv")
print(" - group_cv_fold_group_counts.png")
print(" - group_cv_fold_class_counts.csv")
print(" - group_cv_fold_class_counts.png")
print(" - meaning_lock_item_mapping.csv")
print(" - time_resolved_decoding_accuracy.png")
print(" - time_resolved_decoding_auc.png")
print(" - group_permutation_test_time_resolved.csv")
print(" - group_permutation_test_clusters.csv")
print(" - group_permutation_test_null_max_statistics.csv")
print(" - group_permutation_test_full_null_distribution.csv")
print(" - group_permutation_test_significance.png")
print(" - group_permutation_test_pvalues.png")
print(" - time_resolved_decoding_by_channel.csv")
print(" - time_resolved_decoding_by_channel.png")
print(" - svm_weights_and_haufe_by_time.csv")
print(" - svm_haufe_channel_importance_summary.csv")
print(" - svm_channel_weight_abs_heatmap.png")
print(" - svm_channel_weight_signed_heatmap.png")
print(" - haufe_pattern_abs_heatmap.png")
print(" - haufe_pattern_signed_heatmap.png")
print(" - svm_weight_vs_haufe_channel_summary.png")
print(" - erp_known_vs_pseudo.csv")
print(" - erp_known_vs_pseudo.png")
print(" - erp_difference_heatmap.png")
print(" - haufe_fold_patterns.csv")
print(" - haufe_fold_stability.csv")
print(" - haufe_fold_stability.png")
print(" - significant_cluster_haufe_summary.csv")
print(" - significant_cluster_<id>_haufe_barplot.png")
print("全体レベルの追加出力:")
print(" - group_all_participant_decoding.csv")
print(" - group_mean_decoding.csv")
print(" - group_decoding_clusters.csv")
print(" - group_decoding_significance.png")
print(" - group_mean_haufe_pattern.csv")
print(" - group_mean_haufe_pattern.png")
print(" - stimulus_characteristics_items.csv")
print(" - stimulus_characteristics_summary.csv")
print(" - stimulus_characteristics_comparison.png")