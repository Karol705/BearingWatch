# BearingWatch

Bearing fault classification from vibration signals, with a Streamlit demo and a separate view of saved validation results.

The project uses the CWRU Bearing Data Center dataset to classify each signal window as **normal**, **ball fault**, **inner-race fault**, or **outer-race fault**. It compares generalization across motor loads and fault sizes, including failed experiments. It does not predict defect size, time to failure, or remaining useful life.

## Application preview

### Recording analysis
Predictions on a training recording, shown to demonstrate the application.
The share of agreeing windows is not a probability of a correct diagnosis.

![BearingWatch demo](docs/images/demo.webp)

### Validation results
Saved results from leave-one-load-out development evaluation.

![BearingWatch validation](docs/images/validation.webp)

## Results

The selected model is a Random Forest with 300 trees, maximum depth 4, and nine time-domain and spectral features.

### Development evaluation: leave one motor load out

The dataset contains 40 recordings and 2,331 non-overlapping windows. Each fold trains on 30 recordings from three loads and evaluates on 10 recordings from the remaining load. Fault sizes 0.007, 0.014 and 0.021 inches are represented in both parts of every fold. Entire recordings stay together.

| **Held-out load** | **Accuracy** | **Macro-F1** | **Windows** |
| ----------------- | ------------ | ------------ | ----------- |
| 0 HP              | 0.9482       | 0.9588       | 560         |
| 1 HP              | 1.0000       | 1.0000       | 590         |
| 2 HP              | 0.9153       | 0.9282       | 590         |
| 3 HP              | 0.8646       | 0.8832       | 591         |

**Mean fold macro-F1: 0.9426. Worst fold macro-F1: 0.8832.** The mean gives each load equal weight. These are development results: these conditions were inspected during project development, not an untouched final test.

Errors are unevenly distributed. For example, recording 108 (inner-race fault, 0.007 inches, 3 HP) had **0/60 correctly classified windows** in its held-out-load fold. This failure is visible on the validation page.

### Generalization to an unseen fault size

A model trained on normal recordings and faults of 0.007 and 0.014 inches achieved **accuracy 0.0847** and **macro-F1 0.0642** on faults of 0.021 inches. This test contained only the three fault classes; its macro-F1 is therefore not directly comparable to the four-class load evaluation.

Subsequent leave-one-size-out experiments were developmental because all three sizes had then been inspected:

| **Held-out size** | **Baseline macro-F1** | **Baseline + envelope** | **Envelope only** |
| ----------------- | --------------------- | ----------------------- | ----------------- |
| 0.007 inches      | 0.8919                | 0.5273                  | 0.4922            |
| 0.014 inches      | 0.1599                | 0.1645                  | 0.1837            |
| 0.021 inches      | 0.0642                | 0.0481                  | 0.1437            |

The tested envelope-band features did not provide reliable generalization across fault sizes. They are retained as an experiment; the demo model uses only the nine baseline features.

## Signal processing and model

1. Select the explicitly named drive-end (`DE`) signal from the MATLAB file.
2. Resample normal recordings from 48 kHz to 12 kHz with `scipy.signal.resample_poly`. Selected fault recordings already use 12 kHz.
3. Split into non-overlapping windows of 2,048 samples, approximately 0.171 seconds. Discard the incomplete final window.
4. Calculate RMS, crest factor, and Pearson kurtosis.
5. Estimate PSD using Welch: Hann window, segments of 1,024 samples, overlap of 512, constant detrending, density scaling.
6. Integrate PSD over six 1 kHz bands spanning 0–6 kHz, interpolating band-edge values. Normalize by the sum of band powers.
7. Classify each window with the Random Forest.

The demo reports the most frequent window class and its share. **Window share is not a calibrated probability of a correct diagnosis.** A vote over windows cannot repair a recording for which all windows are misclassified.

## Environment

Development used **Python 3.13.5** on Windows and the package versions pinned in `requirements.txt`. Installation and a prediction check were confirmed in a separate virtual environment on the author’s machine. Cross-platform compatibility has not been established.

## Quick start

Clone the repository first:

```powershell
git clone https://github.com/Karol705/BearingWatch.git
cd BearingWatch
```

Run the remaining commands from this directory. The following commands target Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

The demo model is generated locally. The steps below download raw recordings, build the feature table, and train the model.

### 1. Download the 40 selected recordings

The following PowerShell block downloads the selected source files without redistributing raw recordings in this repository. It skips existing files and uses temporary files for incomplete downloads.

```powershell
$recordingIds = @(
    97,98,99,100,
    105,106,107,108,
    118,119,120,121,
    130,131,132,133,
    169,170,171,172,
    185,186,187,188,
    197,198,199,200,
    209,210,211,212,
    222,223,224,225,
    234,235,236,237
)

New-Item -ItemType Directory -Force -Path "data/raw" | Out-Null

foreach ($recordingId in $recordingIds) {
    $destination = "data/raw/$recordingId.mat"
    if (Test-Path $destination) { continue }

    $temporary = "$destination.download"
    $url = "https://engineering.case.edu/sites/default/files/$recordingId.mat"
    Write-Host "Downloading $recordingId.mat"

    try {
        Invoke-WebRequest -Uri $url -OutFile $temporary -ErrorAction Stop
        Move-Item -Path $temporary -Destination $destination -ErrorAction Stop
    }
    catch {
        Remove-Item $temporary -ErrorAction SilentlyContinue
        throw
    }
}
```

If source downloads are unavailable, use the official dataset pages linked below. File parsing and explicit channel selection are checked when the signals are loaded. This download block does not verify source checksums.

### 2. Build the baseline feature table and train the demo model

After downloading the 40 recordings, build the table directly from raw signals:

```powershell
python -m scripts.build_base_dataset
```

This produces `data/processed/features_base.csv` (40 recordings, 2,331 windows, nine model features) and the complete catalog `data/recordings_all.csv`. No historical prediction report is required. If the earlier `features_with_envelope.csv` exists, the builder checks that its nine baseline features agree with the new table before writing output.

Train from `features_base.csv`:

```powershell
python -m scripts.train_demo_model
```

This produces `models/random_forest_demo_v1.joblib`. The model is trained on all 40 recordings; its training accuracy is not a new validation score.

### 3. Start the application

```powershell
python -m streamlit run app.py
```

- **Demo:** computes predictions with the model trained on all 40 recordings. The selectable examples are training recordings.
- **Validation:** reads saved held-out-load predictions from `reports/all_sizes_by_load/`. It does not use the demo model to recreate validation predictions.

If the validation reports are missing, regenerate them with the command below.

## Reproduce the selected evaluation

Using `features_base.csv`, built in the previous step:

```powershell
python -m scripts.evaluate_all_sizes_by_load
```

This creates four independently trained forests and writes:

- `reports/all_sizes_by_load/fold_metrics.csv`
- `reports/all_sizes_by_load/predictions.csv`
- `reports/all_sizes_by_load/per_recording.csv`
- `reports/all_sizes_by_load/confusion_matrix.csv`

Each window receives one held-out-load prediction. The combined confusion matrix aggregates those predictions, not predictions from the final all-data model.

The standalone predictor can be run with:

```powershell
python -m scripts.predict_recording data/raw/105.mat --signal-key X105_DE_time --sample-rate 12000
python -m scripts.predict_recording data/raw/97.mat --signal-key X097_DE_time --sample-rate 48000
```

Use the verified source sample rate and the exact signal key. Some MATLAB files contain more than one DE variable.

## Repository structure

| **Path**                                    | **Purpose**                                                                |
| ------------------------------------------- | -------------------------------------------------------------------------- |
| `bearingwatch/config.py`                    | Class labels and feature names                                             |
| `bearingwatch/data.py`                      | Signal loading and resampling                                              |
| `bearingwatch/features.py`                  | Time and frequency feature calculations                                    |
| `bearingwatch/inference.py`                 | Window-level feature tables                                                |
| `bearingwatch/plots.py`                     | Signal and prediction plots                                                |
| `scripts/`                                  | Training, evaluation, and exploratory entry points                         |
| `app.py`                                    | Streamlit demo                                                             |
| `pages/1_Walidacje.py`                      | Saved validation results                                                   |
| `data/recordings_all.csv`                   | Complete 40-recording catalog generated from raw files                     |
| `data/processed/features_base.csv`          | Nine baseline features for all 40 recordings                               |
| `reports/`                                  | Selected numerical experiment results                                      |
| `models/`                                   | Locally generated model artifacts                                          |

Older scripts document the experimental progression and may require intermediate files not included in the repository. The main pipeline is raw recordings → `build_base_dataset` → `evaluate_all_sizes_by_load` / `train_demo_model` → Streamlit. Do not assume every historical script is a standalone pipeline.

## Data provenance

Source: [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter).

- [Normal baseline data](https://engineering.case.edu/bearingdatacenter/normal-baseline-data)
- [12 kHz drive-end fault data](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data)

All selected signals use the drive-end channel. Outer-race faults use the 6 o'clock position. The selected normal recordings use a source rate of 48 kHz; selected fault recordings use 12 kHz.

| **Class / fault size** | **0 HP** | **1 HP** | **2 HP** | **3 HP** |
| ---------------------- | -------- | -------- | -------- | -------- |
| Normal                 | 97       | 98       | 99       | 100      |
| Inner race / 0.007     | 105      | 106      | 107      | 108      |
| Ball / 0.007           | 118      | 119      | 120      | 121      |
| Outer race / 0.007     | 130      | 131      | 132      | 133      |
| Inner race / 0.014     | 169      | 170      | 171      | 172      |
| Ball / 0.014           | 185      | 186      | 187      | 188      |
| Outer race / 0.014     | 197      | 198      | 199      | 200      |
| Inner race / 0.021     | 209      | 210      | 211      | 212      |
| Ball / 0.021           | 222      | 223      | 224      | 225      |
| Outer race / 0.021     | 234      | 235      | 236      | 237      |

Raw source recordings are not bundled. The retained feature table is derived from these recordings.

## Limitations

- Windows from the same recording are correlated; they are not independent experimental repetitions.
- Holding out a motor load does not establish generalization to a new machine or an independently sampled bearing.
- The dataset contains seeded faults under laboratory conditions, not a monitored degradation trajectory.
- Resampling aligns sampling rates but does not remove every possible difference between healthy and faulty acquisition conditions.
- Performance on unseen fault sizes was poor and is reported explicitly.
- Some held-out recordings are systematically misclassified despite good aggregate metrics.
- The classifier always selects one of its known classes; it has no validated unknown-fault rejection mechanism.
- No remaining-life estimation, industrial reliability claim, or neural-network benchmark is provided.

## Verification status

The author confirmed that the consolidated raw-to-feature build produces 40 recordings and 2,331 windows and that the load evaluation reproduces the reported metrics. Installation and a prediction check were also confirmed in a separate virtual environment on the same Windows machine.

A complete download-to-application run from a fresh clone has not yet been confirmed. The historical experimental scripts may still require intermediate files; the supported main workflow is documented above.
