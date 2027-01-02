"""Beat labels: cardiologist annotation symbols grouped into AAMI EC57 classes [aami-ec57].

AAMI classes
- N  normal, bundle-branch block, atrial or nodal escape
- S  supraventricular ectopic (atrial, aberrated atrial, nodal premature)
- V  ventricular ectopic (premature ventricular contraction, ventricular escape)
- F  fusion of ventricular and normal
- Q  paced or unclassifiable (left out of both classification goals)

Grouping and the exclusion of Q follow de Chazal et al. [dechazal2004].
The "bbb" goal keeps left (L) and right (R) bundle-branch block beats apart
from normal beats [huang2014].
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

# Classification goals. "binary" and "aami4" group AAMI classes; "bbb" works on
# annotation symbols and splits AAMI N into normal and left/right bundle-branch
# block beats, as in Huang et al. [huang2014].
TASKS = {
    "binary": {"N": "Normal", "S": "Abnormal", "V": "Abnormal", "F": "Abnormal"},
    "aami4": {"N": "N", "S": "S", "V": "V", "F": "F"},
    "bbb": {"N": "N", "e": "N", "j": "N", "L": "LBBB", "R": "RBBB",
            "A": "S", "a": "S", "J": "S", "S": "S",
            "V": "V", "E": "V", "F": "F"},
}
# Which Beats field a goal's mapping reads.
TASK_FIELD = {"binary": "aami", "aami4": "aami", "bbb": "symbol"}
CLASSES = {"binary": ["Normal", "Abnormal"], "aami4": ["N", "S", "V", "F"],
           "bbb": ["N", "LBBB", "RBBB", "S", "V", "F"]}
# Metric used to rank models for each goal.
PRIMARY_METRIC = {"binary": "f1_abnormal", "aami4": "macro_f1", "bbb": "macro_f1"}
# The goals of the main comparison study (every stage runs both).
STUDY_TASKS = ["binary", "aami4"]

DESCRIPTIONS = {
    "N": "normal or bundle-branch block",
    "S": "supraventricular ectopic",
    "V": "ventricular ectopic",
    "F": "fusion",
    "Q": "paced or unclassifiable",
    "Normal": "normal (AAMI N)",
    "Abnormal": "abnormal (AAMI S, V or F)",
    "LBBB": "left bundle-branch block",
    "RBBB": "right bundle-branch block",
}
