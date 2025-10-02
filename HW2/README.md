## Overlapping Sliding Windows Anomaly Detection

**Course:** CSCI 6840 – Data Mining  
**Assignment:** HW2 – Anomaly Detection with Overlapping Sliding Windows  
**Dataset:** `AG_NO3_fill_cells_remove_NAN.csv` (column: `NO3N`, ordered by `Date`)


>**Threshold-based Anomaly Detection**
>
> Fixed-window (stepsize 1) - For each window:
>- Compute the **q-percentile threshold** (`numpy.percentile(..., method="linear")`)  
>- Label **only the newly added point** (at index `i+W-2`) as **normal** or **anomaly** 
>- Use a **one-sided upper-tail rule** (e.g., a point is anomalous if it is ≥ to the q-th percentile of current window)  
>- Count **contiguous runs of anomalies** and compare to the ground-truth total of 77 anomaly events

### Implementation

`DetectAnomalies` class (`main.py`):

- `detect(W, q, label_first_window=False, two_sided=False)` → runs sliding-window detection
- `contiguous_event_count()` → counts contiguous runs of anomalies (event-level comparison)
- `compute_metrics(ground_truth_mask)` → calculates **TP, FP, FN, TN, Normal & Anomaly Accuracy**  
- `plot(out)` → generates figure (with anomalies marked)
- `export_anomalies(csv)` → saves `[Date, NO3N, Anomaly]` to CSV 


### Parameters: W and q

- **Window size W = 2000** balances stability and responsiveness.  
  - Larger windows (≈ 1500–2500) stabilize percentile estimation under non-stationarity. A small window is too sensitive to noise; too large and it lags behind distribution changes.

- **Percentile q = 99.95 (upper-tail, one-sided)**  
  - High thresholds prevent over-flagging.  
  - Contiguous anomaly counts evolve as:  
    - `q = 99.90` → 104 events
    - `q = 99.91` → 98 events 
    - `q = 99.92` → 94 events
    - `q = 99.93` → 87 events
    - `q = 99.94` → 81 events
    - `q = 99.95` → **78 events**
    - `q = 99.96` → 69 event
    - `q = 99.97` → 60 events
    - `q = 99.98` → 54 events  
  - Ground truth = 77 events ∴ `q=99.95` is the closest match.  

- **Labeling:**  
  - Only the **newly added point** from the second window onward is labeled. The first window is not labeled and keeps the labeling consistent with step=1 logic.

### Results

- **Detected anomaly points:** 126  
- **Contiguous anomaly events:** 78

![Detected Anomalies](anomalies.png)


### Metrics (when ground truth mask available)

Confusion Matrix Terms:

- **TP (True Positive):** predicted anomaly & actually anomaly  
- **FP (False Positive):** predicted anomaly but actually normal  
- **FN (False Negative):** predicted normal but actually anomaly  
- **TN (True Negative):** predicted normal & actually normal  

From these:  

- **Normal accuracy:** TN / (TN + FP)  
- **Anomaly accuracy:** TP / (TP + FN)  

**Target**:  
- Normal accuracy ≥ 80%  
- Anomaly accuracy ≥ 75%  
