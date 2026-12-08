"""Discrete selection after aggregating posterior risks (never a path selector)."""
import numpy as np


def signed_minimum(grid, gaps, axis=-1):
    """Report zero for equally close opposite minimizers, even off-grid."""
    m, gaps = np.asarray(grid), np.asarray(gaps)
    if m.ndim != 1 or not len(m) or gaps.shape[axis] != len(m) or not np.isfinite(gaps).all():
        raise ValueError("Expected finite risk gaps aligned with a nonempty candidate grid")
    gaps = np.moveaxis(gaps,axis,-1)
    winner = gaps == gaps.min(axis=-1,keepdims=True)
    magnitude = np.where(winner,np.abs(m),np.inf).min(axis=-1,keepdims=True)
    return np.sum(np.where(winner & (np.abs(m)==magnitude),m,0),axis=-1)


def risk_index(grid, gaps, family="reimherr", axis=-1):
    """Index of the reported value when it exists on the grid (legacy API)."""
    if family not in {"reimherr","wiesenfarth"}: raise ValueError("Unknown risk family")
    m=np.asarray(grid)
    match=m==np.asarray(signed_minimum(m,gaps,axis))[...,None]
    if not match.any(axis=-1).all(): raise ValueError("Split tie reports zero off-grid; use signed_minimum")
    return match.argmax(axis=-1)
