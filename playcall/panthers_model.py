"""Full-game scrimmage forecasts from pre-snap state and public nflverse data."""

import argparse
import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from playcall.data import RELEASES
from playcall.models import _git_commit

CUTOFF = date(2026, 11, 30)
TARGET_GAME = "2026_12_CAR_TB"
SEASONS = (2024, 2025, 2026)
DEFAULT_MODEL_PATH = Path("models/panthers.joblib")
MODEL_NAME = "Full-game logistic regression"
MODEL_REVISION = "1"
VALIDATION_START = "2025-11-01"
TEST_START = "2026-09-01"
DIRECTIONS = {"left", "middle", "right"}
CALLS = ("run", "pass")
RECENT_COLUMNS = ("previous_one", "previous_two", "previous_three")
PBP_COLUMNS = (
    "game_id",
    "play_id",
    "season",
    "season_type",
    "game_date",
    "play_type",
    "posteam",
    "defteam",
    "posteam_type",
    "down",
    "ydstogo",
    "yardline_100",
    "game_seconds_remaining",
    "score_differential",
    "qtr",
    "penalty",
    "qb_kneel",
    "qb_spike",
    "qb_scramble",
    "sack",
    "run_location",
    "pass_length",
    "pass_location",
    "yards_gained",
    "interception",
    "fumble_lost",
)


def _training_plays(raw):
    frame = raw.loc[
        raw["game_date"].astype(str).lt(CUTOFF.isoformat())
        & raw["game_id"].ne(TARGET_GAME)
        & raw["season"].isin(SEASONS)
        & raw["season_type"].isin(("REG", "POST"))
        & raw["qtr"].between(1, 4)
        & raw["play_type"].isin(CALLS)
        & raw["down"].between(1, 4)
        & raw["ydstogo"].between(1, 99)
        & raw["yardline_100"].between(1, 99)
        & raw["game_seconds_remaining"].between(0, 3600)
        & ~raw["penalty"].eq(1)
        & ~raw["qb_kneel"].eq(1)
        & ~raw["qb_spike"].eq(1)
    ].dropna(subset=["game_id", "game_date", "play_id", "score_differential", "posteam", "defteam"])
    frame = frame.sort_values(["game_date", "game_id", "play_id"]).copy()
    calls = frame.groupby(["game_id", "posteam"], sort=False)["play_type"]
    for offset, column in enumerate(RECENT_COLUMNS, 1):
        frame[column] = calls.shift(offset).fillna("none")
    direction = frame["run_location"]
    length = frame["pass_length"]
    location = frame["pass_location"]
    run = frame["play_type"].eq("run") & direction.isin(DIRECTIONS) & ~frame["qb_scramble"].eq(1)
    targeted = (
        frame["play_type"].eq("pass")
        & length.isin(("short", "deep"))
        & location.isin(DIRECTIONS)
        & ~frame["sack"].eq(1)
    )
    frame["concept"] = pd.Series(None, index=frame.index, dtype="object")
    frame.loc[run, "concept"] = direction[run].str.title() + " run"
    frame.loc[targeted, "concept"] = length[targeted].str.title() + " pass " + location[targeted]
    frame["turnover"] = frame["interception"].eq(1) | frame["fumble_lost"].eq(1)
    frame["is_home"] = frame["posteam_type"].eq("home")
    return frame


def _features(plays):
    distance = plays["ydstogo"].to_numpy(dtype=float)
    field = plays["yardline_100"].to_numpy(dtype=float)
    clock = plays["game_seconds_remaining"].to_numpy(dtype=float)
    score = plays["score_differential"].to_numpy(dtype=float)
    down = plays["down"].to_numpy(dtype=int).astype(str)
    distance_band = np.digitize(distance, [2, 4, 7, 10, 11, 16]).astype(str)
    clock_band = np.digitize(clock, [120, 360, 900, 1800, 1920, 2700]).astype(str)
    score_band = np.digitize(score, [-14, -7, -3, 0, 1, 4, 8, 15]).astype(str)
    return plays.loc[:, ["posteam", "defteam", *RECENT_COLUMNS]].assign(
        is_home=plays["is_home"].astype(str),
        down=down,
        distance_band=distance_band,
        situation=np.char.add(np.char.add(down, "/"), distance_band),
        field_band=np.digitize(field, [5, 11, 21, 41, 61, 81, 96]).astype(str),
        clock_band=clock_band,
        score_band=score_band,
        game_script=np.char.add(np.char.add(clock_band, "/"), score_band),
        log_distance=np.log1p(distance),
        field_scaled=field / 100,
        clock_scaled=clock / 3600,
        score_scaled=np.clip(score, -35, 35) / 14,
        late_score=np.clip(score, -35, 35) / 14 * (1 - clock / 3600) ** 2,
    )


def _state_frame(state):
    recent = state.recent_calls or (state.previous_call,)
    previous = {column: call for column, call in zip(RECENT_COLUMNS, reversed(recent))}
    return pd.DataFrame(
        [
            {
                "posteam": state.offense,
                "defteam": state.defense,
                "is_home": state.is_home,
                "down": state.down,
                "ydstogo": state.distance,
                "yardline_100": state.yardline_100,
                "score_differential": state.score_differential,
                "game_seconds_remaining": state.game_seconds_remaining,
                **{column: previous.get(column) or "none" for column in RECENT_COLUMNS},
            }
        ]
    )


def _fit(features, labels):
    category_columns = features.select_dtypes(exclude="number").columns.tolist()
    preprocessor = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), category_columns),
        remainder="passthrough",
    )
    return make_pipeline(
        preprocessor,
        LogisticRegression(C=0.2, solver="lbfgs", max_iter=350, tol=1e-4),
    ).fit(features, labels)


def _fit_classifiers(frame):
    features = _features(frame)
    classifiers = {"call": _fit(features, frame["play_type"])}
    for call in CALLS:
        known = frame["play_type"].eq(call) & frame["concept"].notna()
        classifiers[call] = _fit(features.loc[known], frame.loc[known, "concept"])
    return classifiers


def _probabilities(model, features):
    return pd.DataFrame(model.predict_proba(features), index=features.index, columns=model.classes_)


def _evaluate(classifiers, train, holdout):
    features = _features(holdout)
    calls = _probabilities(classifiers["call"], features)
    predicted_call = calls.idxmax(axis=1)
    concept_by_call = {call: classifiers[call].predict(features) for call in CALLS}
    predicted_concept = np.where(
        predicted_call.eq("pass"), concept_by_call["pass"], concept_by_call["run"]
    )
    league_pass_rate = float(train["play_type"].eq("pass").mean())
    baseline_call = "pass" if league_pass_rate >= 0.5 else "run"
    pass_label = holdout["play_type"].eq("pass").astype(float)
    scored = holdout["concept"].notna()
    car = holdout["posteam"].eq("CAR")
    car_scored = car & scored
    counts = train["concept"].value_counts()
    baseline_concept = counts.loc[counts.index.str.contains(baseline_call)].idxmax()
    actual_concept = holdout["concept"]
    correct_call = holdout["play_type"].eq(predicted_call)
    correct_concept = actual_concept.eq(predicted_concept)
    return {
        "train_through": str(train["game_date"].max()),
        "start": str(holdout["game_date"].min()),
        "end": str(holdout["game_date"].max()),
        "games": int(holdout["game_id"].nunique()),
        "plays": len(holdout),
        "run_pass_accuracy": float(correct_call.mean()),
        "run_pass_baseline_accuracy": float(holdout["play_type"].eq(baseline_call).mean()),
        "log_loss": float(log_loss(holdout["play_type"], calls.to_numpy(), labels=calls.columns)),
        "brier": float((calls["pass"] - pass_label).pow(2).mean()),
        "concept_labeled": int(scored.sum()),
        "concept_label_coverage": float(scored.mean()),
        "concept_accuracy": float(correct_concept[scored].mean()),
        "concept_baseline_accuracy": float(actual_concept[scored].eq(baseline_concept).mean()),
        "car_plays": int(car.sum()),
        "car_run_pass_accuracy": float(correct_call[car].mean()) if car.any() else None,
        "car_concept_labeled": int(car_scored.sum()),
        "car_concept_accuracy": float(correct_concept[car_scored].mean())
        if car_scored.any()
        else None,
    }


class PanthersModel:
    """Predict an eligible run/pass, directional concept, and empirical gain distribution."""

    def __init__(self, classifiers, outcomes, report):
        self.classifiers = classifiers
        self.outcomes = outcomes
        self.report = report
        self.version = report["model_version"]
        self.dataset_version = report["dataset_version"]

    def call_probabilities(self, state):
        model = self.classifiers["call"]
        probabilities = _probabilities(model, _features(_state_frame(state))).iloc[0]
        return {
            **{f"p_{call}": float(probabilities[call]) for call in CALLS},
            "selected_model": MODEL_NAME,
        }

    def predict_setups(self, state, prediction):
        features = _features(_state_frame(state))
        setups = {}
        for call in CALLS:
            probabilities = _probabilities(self.classifiers[call], features).iloc[0]
            counts = self.report["label_counts"][call]
            setups[call] = {
                "n": sum(counts.values()),
                "label_coverage": sum(counts.values()) / self.report["call_counts"][call],
                "options": [
                    {
                        "concept": concept,
                        "conditional_share": float(probability),
                        "weighted_share": float(probability * prediction[f"p_{call}"]),
                        "samples": counts[concept],
                        "personnel": "Unavailable",
                        "formation": "Unavailable",
                    }
                    for concept, probability in probabilities.sort_values(ascending=False).items()
                ],
            }
        return setups

    def predict(self, state):
        prediction = self.call_probabilities(state)
        return {**prediction, "setups": self.predict_setups(state, prediction)}

    def outcome_distribution(self, state, call):
        sample = self.outcomes[call]
        situation = (
            sample["down"].eq(state.down)
            & sample["ydstogo"].sub(state.distance).abs().le(3)
            & sample["yardline_100"].sub(state.yardline_100).abs().le(15)
        )
        nearby = sample.loc[situation]
        offense = nearby.loc[nearby["posteam"].eq(state.offense)]
        if len(offense) >= 30:
            nearby = offense
        if len(nearby) < 30:
            nearby = sample
        spot = state.yardline_100
        frequencies = nearby.assign(
            yards=nearby["yards_gained"].clip(spot - 100, spot).astype(int)
        ).value_counts(["yards", "turnover"], normalize=True)
        return [
            {
                "yards": int(yards),
                "turnover": bool(turnover),
                "touchdown": bool(yards >= spot and not turnover),
                "safety": bool(yards <= spot - 100 and not turnover),
                "probability": float(probability),
            }
            for (yards, turnover), probability in frequencies.items()
        ]


def _source_path(root, season, fetch_missing):
    path = root / f"pbp_{season}.parquet"
    url = f"{RELEASES}/pbp/play_by_play_{season}.parquet"
    if path.is_file():
        return path, url
    if not fetch_missing:
        raise FileNotFoundError(f"{path} is missing. Use --fetch-missing to download it.")
    root.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=root, delete=False) as output:
                temporary = Path(output.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)
        missing = set(PBP_COLUMNS) - set(pq.read_schema(temporary).names)
        if missing:
            raise ValueError(f"Missing nflverse columns for {season}: {sorted(missing)}")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path, url


def train_panthers_model(data_root, model_path=DEFAULT_MODEL_PATH, *, fetch_missing=False):
    frames = []
    sources = []
    for season in SEASONS:
        path, url = _source_path(Path(data_root), season, fetch_missing)
        frames.append(pd.read_parquet(path, columns=list(PBP_COLUMNS)))
        sources.append(
            {"season": season, "url": url, "sha256": sha256(path.read_bytes()).hexdigest()}
        )
    frame = _training_plays(pd.concat(frames, ignore_index=True))
    dates = frame["game_date"].astype(str)
    earlier = frame.loc[dates.lt(VALIDATION_START)]
    prior_test = frame.loc[dates.lt(TEST_START)]
    validation = frame.loc[dates.ge(VALIDATION_START) & dates.lt(TEST_START)]
    test = frame.loc[dates.ge(TEST_START)]
    if any(split.empty for split in (earlier, validation, test)):
        raise ValueError("The source files must cover all three chronological evaluation periods.")
    dataset_version = sha256(
        json.dumps([CUTOFF.isoformat(), sources], sort_keys=True).encode()
    ).hexdigest()[:16]
    report = {
        "model_version": f"car-tb-fullgame-v{MODEL_REVISION}-{dataset_version}",
        "dataset_version": dataset_version,
        "selected_model": MODEL_NAME,
        "git_commit": _git_commit(),
        "cutoff_exclusive": CUTOFF.isoformat(),
        "last_training_game_date": str(frame["game_date"].max()),
        "training_games": int(frame["game_id"].nunique()),
        "training_plays": len(frame),
        "training_car_plays": int(frame["posteam"].eq("CAR").sum()),
        "call_counts": frame["play_type"].value_counts().to_dict(),
        "label_counts": {
            call: frame.loc[frame["play_type"].eq(call), "concept"].value_counts().to_dict()
            for call in CALLS
        },
        "sources": sources,
        "validation": _evaluate(_fit_classifiers(earlier), earlier, validation),
        "test": _evaluate(_fit_classifiers(prior_test), prior_test, test),
    }
    outcome_columns = ["posteam", "down", "ydstogo", "yardline_100", "yards_gained", "turnover"]
    outcomes = {
        call: frame.loc[frame["play_type"].eq(call), outcome_columns]
        .dropna()
        .reset_index(drop=True)
        for call in CALLS
    }
    checkpoint = {"classifiers": _fit_classifiers(frame), "outcomes": outcomes, "report": report}
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        joblib.dump(checkpoint, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def load_panthers_model(path=DEFAULT_MODEL_PATH):
    return PanthersModel(**joblib.load(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args(argv)
    report = train_panthers_model(args.data_root, args.model_path, fetch_missing=args.fetch_missing)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
