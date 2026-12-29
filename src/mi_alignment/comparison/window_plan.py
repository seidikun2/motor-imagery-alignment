"""Shared timing and comparison definitions for the window experiment and audit."""

# Relative to the available segment (ms). Same decision time for the last four.
SEGMENTS = {
    "early": (0, 1000),
    "middle": (250, 1250),
    "late": (500, 1500),
    "half": (1000, 1500),
    "short": (750, 1500),
    "full": (0, 1500),
}
CROPS = ("early", "middle", "late")
REFERENCE = "middle"
CHOICES = (REFERENCE, "late", "crop_both", "power", "bank", "rbf", "lda")
# Reserve all planned comparisons in Holm correction even if data are missing.
CONTRASTS = {
    "timing": [
        ("early", "middle"),
        ("late", "middle"),
        ("half", "late"),
        ("short", "late"),
        ("full", "late"),
        ("full", "early"),
    ],
    "feeding": [
        ("crop_train", "middle"),
        ("crop_test", "late"),
        ("crop_both", "late"),
        ("crop_both", "crop_test"),
        ("crop_both", "full"),
        ("concatenate", "late"),
    ],
    "representation": [
        (s, REFERENCE) for s in ("power", "diagonal", "bank", "beta", "rbf", "lda")
    ],
    "calibration": [
        ("eight", "six"),
        ("twelve", "six"),
        ("middle", "six"),
        ("middle", "eight"),
    ],
    "selection": [("past_choice", REFERENCE), ("past_choice", "late")],
    "transfer": [
        ("previous", "middle"),
        ("centered", "previous"),
        ("pooled", "middle"),
        ("centered", "middle"),
    ],
    "control": [("high", "chance"), ("middle", "chance"), ("middle", "high")],
}

OVERVIEW = [
    ("eight", "six"),
    ("full", "late"),
    ("crop_both", "late"),
    ("bank", "middle"),
    ("centered", "previous"),
    ("pooled", "middle"),
    ("past_choice", "middle"),
]
