"""Optional CSV archives. Writers live for one job; no posterior draws are saved."""
import csv
import gzip
import numpy as np


class DetailArchive:
    """Own optional compressed CSV writers for one compact run.

    Writers open lazily on the caller’s exit stack; posterior draws are not
    archived.
    """
    def __init__(self, stack, dest, level):
        self.stack, self.dest, self.level = stack, dest, level
        self.writers = {}

    def cell(self, method, target, location):
        """Bind subsequent records to one method, target and prior setting."""
        return CellDetails(self, dict(method=method, target=target, location=location))

    def write(self, table, identity, row):
        """Append a record, opening the compressed table on its first use."""
        if table not in self.writers:
            fields = (["path", "best_m", "best_abs_m", "direction", "discrepancy"]
                      if table == "paths" else
                      ["path", "m", "direction", "discrepancy", "r1", "r2", "fixed_risk", "candidate_risk"])
            handle = self.stack.enter_context(gzip.open(self.dest / (table+".csv.gz"), "wt", newline="", encoding="utf-8"))
            writer = csv.DictWriter(handle, fieldnames=[*identity, *fields])
            writer.writeheader()
            self.writers[table] = writer
        self.writers[table].writerow({**identity, **row})


class CellDetails:
    """Attach method, target and prior location to the path and candidate records for one cell."""
    def __init__(self, archive, identity):
        self.archive, self.identity = archive, identity
        self.candidates = archive.level == "candidates"

    def path(self, path, m, magnitude, direction, loss):
        """Record the signed selection, winning magnitude and attained loss.

        A split tie can have best_m zero but positive best_abs_m. In that
        case discrepancy is not necessarily the loss at zero.
        """
        self.archive.write("paths", self.identity, dict(path=path, best_m=int(m),
            best_abs_m=int(magnitude), direction=direction, discrepancy=loss))

    def candidate(self, path, m, direction, loss, **extra):
        """Record a signed comparison and any supporting coverages or risks."""
        self.archive.write("candidates", self.identity, dict(path=path, m=int(m),
            direction=direction, discrepancy=loss, **extra))

    def lin(self, grid, losses, selections):
        """Save pathwise KL minima even when the summary selects after averaging."""
        for i, (curve, m) in enumerate(zip(losses, selections)):
            best = curve.min()
            magnitude = np.abs(grid[curve == best]).min()
            self.path(i, m, magnitude, "split" if m == 0 and magnitude else "", best)
            if self.candidates:
                for k, loss in zip(grid, curve):
                    self.candidate(i, k, "", loss)
