"""knee-mri: an open-source, runnable prototype for multi-label knee MRI reading.

The package is organised as a small pipeline:

``synthetic`` -> ``io`` -> ``preprocess`` -> ``data`` -> ``models`` -> ``train``
-> ``infer`` -> ``submission`` / ``app``

Everything can run end to end on a CPU in a couple of minutes against
synthetic studies, which makes the repository usable as a reference
implementation, a teaching aid, and a starting point for a real submission.
"""

from knee_mri.labels import FINDINGS, LABELS, NUM_LABELS, SEQUENCES

__version__ = "0.1.0"
__all__ = ["FINDINGS", "LABELS", "NUM_LABELS", "SEQUENCES", "__version__"]
