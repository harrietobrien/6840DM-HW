__author__ = "harrietobrien"

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
import matplotlib.pyplot as plt

@dataclass
class AnomalyMetrics:
    TP: int
    FP: int
    FN: int
    TN: int
    P: int
    N: int
    normal_accuracy: float
    anomaly_accuracy: float

class DetectAnomalies:
    """
    Threshold-based anomaly detection with overlapping sliding windows (step=1)
    """
    def __init__(self, csv_path, value_col="NO3N", date_col="Date"):
        self.csv_path = Path(csv_path)
        self.value = value_col
        self.date = date_col
        self.df = pd.read_csv(self.csv_path,
                              parse_dates=[self.date])
        self.df[self.value] = pd.to_numeric(self.df[self.value],
                                            errors="coerce")
        self.pred = None  # boolean np.ndarray
        self.params_ = {}


    def detect(
        self,
        W: int = 2000,
        q: float = 99.95,
        label_first_window: bool = False,
        two_sided: bool = False,
        lower_q: float = 0.0,
    ):
        """
        Run threshold-based detection.
        W : window size (fixed), step size implicitly = 1
        q : upper-tail percentile for one-sided rule
        label_first_window : if True, label all points in [0:W) with T1
        two_sided : if True, flag x <= q_low OR x >= q_high
        lower_q : lower-tail percentile used when two_sided=True
        """
        x = self.df[self.value].to_numpy(dtype=float)
        n = len(x)
        pred = np.zeros(n, dtype=bool)

        if not (0 < W <= n):
            self.df["Anomaly"] = pred
            self.pred = pred
            return self.df

        # First window thresholds (label only if requested)
        if two_sided:
            T_hi = np.percentile(x[0:W], q, method="linear")
            T_lo = np.percentile(x[0:W], lower_q, method="linear")
            if label_first_window:
                pred[0:W] = (x[0:W] >= T_hi) | (x[0:W] <= T_lo)
        else:
            T = np.percentile(x[0:W], q, method="linear")
            if label_first_window:
                pred[0:W] = x[0:W] >= T

        # Subsequent windows: [i-1, i+W-2], label new_idx = i+W-2
        for start in range(1, n - W + 1):
            end = start + W
            new_idx = end - 1
            window_vals = x[start-1:end-1]
            if two_sided:
                T_hi = np.percentile(window_vals, q, method="linear")
                T_lo = np.percentile(window_vals, lower_q, method="linear")
                pred[new_idx] = (x[new_idx] >= T_hi) | (x[new_idx] <= T_lo)
            else:
                T_i = np.percentile(window_vals, q, method="linear")
                pred[new_idx] = x[new_idx] >= T_i

        self.pred = pred
        self.df["Anomaly"] = pred
        self.params_ = {
            "W": W, "q": q, "two_sided": two_sided, "lower_q": lower_q,
            "label_first_window": label_first_window
        }
        return self.df

    def contiguous_event_count(self) -> int:
        """Count contiguous runs of anomalies (events)."""
        if self.pred is None:
            raise ValueError("Run detect() first.")
        arr = self.pred.astype(int)
        # Identify transitions where a run starts (0 -> 1)
        runs = np.diff(np.concatenate(([0], arr, [0]))) == 1
        return int(np.count_nonzero(runs))

    def compute_metrics(self, ground_truth_mask: np.ndarray) -> AnomalyMetrics:
        """
        Compute TP/FP/FN/TN and the two accuracies (TN/N, TP/P)
        ground_truth_mask: boolean and the same length as the series
        """
        if self.pred is None:
            raise ValueError("Run detect() first.")
        gt = np.asarray(ground_truth_mask, dtype=bool)
        if gt.shape[0] != self.pred.shape[0]:
            raise ValueError("ground_truth_mask length mismatch.")
        pred = self.pred

        # TP (True Positive): predicted anomaly & actually anomaly
        TP = int(np.sum((pred == 1) & (gt == 1)))
        # FP (False Positive): predicted anomaly but actually normal
        FP = int(np.sum((pred == 1) & (gt == 0)))
        # FN (False Negative): predicted normal but actually anomaly
        FN = int(np.sum((pred == 0) & (gt == 1)))
        # TN (True Negative): predicted normal & actually normal
        TN = int(np.sum((pred == 0) & (gt == 0)))
        P = TP + FN  # total anomalies
        N = TN + FP  # total normals
        normal_accuracy = TN / N if N > 0 else float("nan")
        anomaly_accuracy = TP / P if P > 0 else float("nan")
        return AnomalyMetrics(TP, FP, FN, TN, P, N, normal_accuracy, anomaly_accuracy)

    def export_anomalies(self, csv: Path | str) -> Path:
        """Save [Date, value, Anomaly] for reporting"""
        if self.pred is None:
            raise ValueError("Run detect()!")
        out = Path(csv)
        self.df[[self.date, self.value, "Anomaly"]].to_csv(out, index=False)
        return out

    def plot(self, out: Path | str = "anomalies.png"):
        """Plot the series with anomalies marked and save to PNG"""
        if self.pred is None:
            raise ValueError("Run detect() first.")

        out = Path(out)
        dates = self.df[self.date]
        vals = self.df[self.value].to_numpy(dtype=float)
        indices = np.where(self.pred)[0]

        plt.figure(figsize=(12, 4))
        plt.plot(dates, vals, color="steelblue",
                 linewidth=0.8, label="NO₃⁻ levels")
        if indices.size:
            plt.scatter(
                dates.iloc[indices],
                vals[indices],
                color="red",
                s=20,
                marker="o",
                label="Anomalies")
        plt.title(
            f"Nitrate Anomaly Detection "
            f"(W={self.params_.get('W')}, "
            f"q={self.params_.get('q')}, step=1)"
        )
        plt.xlabel("Date/Time")
        plt.ylabel("NO₃⁻")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out)
        plt.close()
        return out




if __name__ == "__main__":
    csv = Path("AG_NO3_fill_cells_remove_NAN-2.csv")
    det = DetectAnomalies(csv)
    det.detect(W=2000, q=99.95, label_first_window=False, two_sided=False)
    print("Contiguous events:", det.contiguous_event_count())
    det.plot("anomalies.png")
    gt = det.df["Student_Flag"].to_numpy(dtype=bool)
    print(det.compute_metrics(gt))
    det.export_anomalies("anomalies_export.csv")
