"""A grid-wide admissibility gate, separate from posterior approximation."""

import numpy as np

from priorlens.core import DefinitionError, InadmissiblePosterior, digest
from priorlens.matching.risk_components import RiskDatasetBank
from priorlens.models.builtin import BuiltinModel


class PathPolicy:
    """Check the required subset sizes and priors across a compact analysis grid.

    A mathematical inadmissibility may trigger a configured whole-path
    redraw; numerical failures are not rejection criteria. The caller-owned
    audit records the conditioning rule and rejected proposals.
    """

    def __init__(self, model, data, requirements, policy, limit, audit, empirical):
        self.model, self.data, self.empirical = model, data, empirical
        self.policy, self.limit, self.audit = policy, limit, audit
        self.bank = None
        self.hook = getattr(model, "check_posterior_admissibility", None)
        standard = type(model) is BuiltinModel
        if policy == "redraw_whole_path" and not callable(self.hook):
            raise DefinitionError(
                "redraw_whole_path requires adapter.check_posterior_admissibility(data, prior)"
            )
        audit.update(policy=policy, max_path_redraws=limit, accepted=0, rejected=0, rejections=[])
        self.requirements = {}
        for count, priors in sorted(requirements.items()):
            unique = {digest(p): p for p in priors}
            actual = []
            for p in unique.values():
                if count < 0:
                    raise DefinitionError(f"Candidate requests a negative data size ({count})")
                if callable(getattr(model, "check_candidate_size", None)):
                    if model.check_candidate_size(count, p) is not None:
                        raise DefinitionError(
                            "check_candidate_size must return None or raise on an impossible size"
                        )
                if count == 0:
                    if not standard and not (
                        getattr(model, "supports_empty_data", False) is True and callable(self.hook)
                    ):
                        raise DefinitionError(
                            "Empty data require a capable adapter (supports_empty_data and a propriety check)"
                        )
                    self.check(model.subset(data, []), p)
                elif standard:
                    # For the registered proper priors, feasibility does not
                    # depend on which nonempty rows are retained.
                    if model.name == "nig" and p["family"] == "jeffreys":
                        if count < 2 or (empirical and np.ptp(data["y"]) == 0):
                            raise InadmissiblePosterior(
                                "No admissible NIG/Jeffreys sample: need two distinct observations"
                            )
                        actual.append(p)
                elif callable(self.hook):
                    actual.append(p)
            if actual:
                self.requirements[count] = actual

    def check(self, subset, prior):
        """Require the model hook to return None or raise InadmissiblePosterior."""
        if self.hook(subset, prior) is not None:
            raise DefinitionError(
                "check_posterior_admissibility must return None or raise InadmissiblePosterior, not return a flag"
            )

    def first_invalid(self, full, prefix):
        """Return the first failing prefix size, prior and exception, or None."""
        for count, priors in self.requirements.items():
            subset = prefix(full, count)
            for p in priors:
                try:
                    self.check(subset, p)
                except InadmissiblePosterior as e:
                    return count, p, e
        return None

    def accept(self, path, propose, prefix):
        """Propose a complete path and check all required prefixes before use.

        Under redraw_whole_path, one inadmissible subset replaces the entire
        sequence for every shared candidate and prior. The resulting sampling
        law is conditional on passing these checks. Numerical solver failures
        do not trigger this mechanism.
        """
        for attempt in range(self.limit + 1):
            full = propose()
            invalid = self.first_invalid(full, prefix)
            if invalid is None:
                self.audit["accepted"] += 1
                return full
            count, p, e = invalid
            event = dict(path=int(path), attempt=attempt + 1, sample_size=count, prior=p, reason=str(e))
            self.audit["rejected"] += 1
            self.audit["rejections"].append(event)
            e.context = {**getattr(e, "context", {}), **event}
            if self.policy == "error":
                raise e
            if attempt == self.limit:
                err = InadmissiblePosterior(f"Whole-path redraw limit ({self.limit}) reached: {e}")
                err.context = e.context
                raise err from e

    def permutations(self, n, paths, seed):
        """Generate one accepted permutation per path, without replacement within a row."""
        rng = np.random.default_rng(seed)
        return np.asarray(
            [
                self.accept(
                    i,
                    lambda: rng.permutation(n),
                    lambda seq, k: self.model.subset(self.data, np.sort(seq[:k])),
                )
                for i in range(paths)
            ]
        )

    def risk_bank(self, sampler, seed, sizes):
        """Share nested pseudo-data across comparisons after checking supplied paths."""
        if self.bank is None:
            sizes = sorted(set(sizes))
            self.bank = RiskDatasetBank(sampler, seed, sizes, path_gate=self.accept)
            for path, indices in enumerate(getattr(self, "orders", ())):
                full = sampler.model.subset(sampler.data, indices, auxiliary=True)
                invalid = self.first_invalid(full, lambda seq, k: sampler.model.subset(seq, np.arange(k)))
                if invalid:
                    raise invalid[2]
                self.bank.paths[path] = full
                self.audit["accepted"] += 1
        return self.bank

    def set_bootstrap_orders(self, orders, reps, n, width):
        """Register predefined bootstrap indices rather than generating new orders."""
        arr = np.asarray(orders)
        if (
            not self.empirical
            or arr.ndim != 2
            or arr.shape[0] != reps
            or arr.shape[1] < width
            or arr.dtype.kind not in "ui"
            or np.any(arr < 0)
            or np.any(arr >= n)
        ):
            raise DefinitionError(
                "bootstrap_orders needs one accepted integer row per bootstrap replication, covering all required sizes"
            )
        self.orders = arr[:, :width]
        self.audit["bootstrap_orders_sha256"] = digest(self.orders)
