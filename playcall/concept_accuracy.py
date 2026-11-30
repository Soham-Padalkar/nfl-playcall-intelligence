"""Compare forecast concepts at the granularity observable in public play-by-play."""

import re

RUN_DIRECTION = re.compile(r"(left|middle|right)(?: (?:end|guard|tackle))? run")
PASS_TARGET = re.compile(r"(short|deep) pass (left|middle|right)")


def normalize_forecast_concept(value):
    """Map a charted concept to its comparable directional family, if available."""
    if not isinstance(value, str):
        return None
    value = " ".join(value.lower().split())
    run = RUN_DIRECTION.fullmatch(value)
    if run:
        return f"{run[1].title()} run"
    if value == "screen pass" or PASS_TARGET.fullmatch(value):
        return value.capitalize()
    return None


def score_concepts(predicted, actual):
    """Measure top-one accuracy and coverage over paired eligible scrimmage snaps."""
    eligible = observed = forecast_comparable = scored = correct = 0
    for prediction, observation in zip(predicted, actual, strict=True):
        prediction = normalize_forecast_concept(prediction)
        observation = normalize_forecast_concept(observation)
        eligible += 1
        observed += observation is not None
        forecast_comparable += prediction is not None
        if prediction is not None and observation is not None:
            scored += 1
            correct += prediction == observation
    return {
        "eligible": eligible,
        "observed": observed,
        "forecast_comparable": forecast_comparable,
        "scored": scored,
        "correct": correct,
        "accuracy": correct / scored if scored else None,
        "coverage": scored / eligible if eligible else None,
    }
