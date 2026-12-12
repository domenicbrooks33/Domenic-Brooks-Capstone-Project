"""Step 6, comparison metrics (paper 2.3.4), fixed before any result is read:
ratio(T) = SST mean / control mean;  distance = mean over T of |ln ratio|;  within band = inside the control's 5-95 % bootstrap band at every T."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compare_to_control(curves: pd.DataFrame, control: pd.DataFrame, aris=(2, 5, 10, 25)):
    """curves: tidy (method, ARI, mean); control: (ARI, mean[, boot_lo, boot_hi]). One row per method."""
    ctl = control.set_index("ARI")
    rows = []
    for m, g in curves.groupby("method"):
        g = g.set_index("ARI")
        row, lr, inside = {"method": m}, [], []
        for a in aris:
            a = float(a)
            r = g.loc[a, "mean"] / ctl.loc[a, "mean"]
            row[f"ratio@{a:g}"] = r
            lr.append(abs(np.log(r)))
            if "boot_lo" in ctl:
                inside.append(ctl.loc[a, "boot_lo"] <= g.loc[a, "mean"] <= ctl.loc[a, "boot_hi"])
        row["distance"] = float(np.mean(lr))
        row["within_band"] = bool(all(inside)) if inside else None
        rows.append(row)
    return pd.DataFrame(rows)
