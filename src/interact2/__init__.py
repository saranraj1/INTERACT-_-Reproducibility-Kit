"""
INTERACT-2: Localized Theory Revision Package.
Implements the formal AGM-grounded hierarchical revision cascade for neurosymbolic world models.
"""

from .theory import Theory
from .detection import AnomalyDetector, calibrate_cusum_threshold
from .localization import AbductiveFaultLocalizer
from .search import AGMHypothesisSearch
from .verification import VerificationGate
from .dataset import (
    PartitionedGridWorldDataset,
    generate_regression_bank,
    generate_adaptation_set,
    generate_heldout_test_set,
    generate_negative_controls
)
from .pipeline import TheoryRevisionPipeline, RevisionResult
from .manifest import generate_interact2_manifest

__all__ = [
    'Theory',
    'AnomalyDetector',
    'calibrate_cusum_threshold',
    'AbductiveFaultLocalizer',
    'AGMHypothesisSearch',
    'VerificationGate',
    'PartitionedGridWorldDataset',
    'generate_regression_bank',
    'generate_adaptation_set',
    'generate_heldout_test_set',
    'generate_negative_controls',
    'TheoryRevisionPipeline',
    'RevisionResult',
    'generate_interact2_manifest'
]
