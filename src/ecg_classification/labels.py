"""Beat labels: cardiologist annotation symbols grouped into AAMI EC57 classes [aami-ec57].

AAMI classes
- N  normal, bundle-branch block, atrial or nodal escape
- S  supraventricular ectopic (atrial, aberrated atrial, nodal premature)
- V  ventricular ectopic (premature ventricular contraction, ventricular escape)
- F  fusion of ventricular and normal
- Q  paced or unclassifiable (left out of both classification goals)

Grouping and the exclusion of Q follow de Chazal et al. [dechazal2004].
"""

# Annotation symbol -> AAMI class. Symbols not listed here are not beats.
# B, n and r do not appear in MIT-BIH but do in INCART/SVDB; they are mapped to
# their usual AAMI class (bundle-branch block -> N, escape -> S, R-on-T -> V).
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N", "B": "N",
    "A": "S", "a": "S", "J": "S", "S": "S", "n": "S",
    "V": "V", "E": "V", "r": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q", "?": "Q",
}

# The two classification goals.
TASKS = {
    "binary": {"N": "Normal", "S": "Abnormal", "V": "Abnormal", "F": "Abnormal"},
    "aami4": {"N": "N", "S": "S", "V": "V", "F": "F"},
}
CLASSES = {"binary": ["Normal", "Abnormal"], "aami4": ["N", "S", "V", "F"]}
# Metric used to rank models for each goal.
PRIMARY_METRIC = {"binary": "f1_abnormal", "aami4": "macro_f1"}

DESCRIPTIONS = {
    "N": "normal or bundle-branch block",
    "S": "supraventricular ectopic",
    "V": "ventricular ectopic",
    "F": "fusion",
    "Q": "paced or unclassifiable",
    "Normal": "normal (AAMI N)",
    "Abnormal": "abnormal (AAMI S, V or F)",
}
