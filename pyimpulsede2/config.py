from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ImpulseDE2Config:
    """Configuration for ImpulseDE2 analysis."""

    case_control: bool = False
    confounders: Optional[list[str]] = None
    identify_transients: bool = False
    q_threshold: float = 0.05
    max_iter: int = 1000
    tol: float = 1e-8
    history_size: int = 10
    dispersions_external: Optional[np.ndarray] = None
    size_factors_external: Optional[np.ndarray] = None
    verbose: bool = True
