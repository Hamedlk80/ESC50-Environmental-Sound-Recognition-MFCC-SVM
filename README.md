# Environmental Sound Recognition with MFCCs and Support Vector Machines

**Author** · Mohammadali Lotfikooshali  
**Course** · Speech and Speaker Recognition  
**Program** · M.Sc. in Computer Engineering (Artificial Intelligence)  
**University** · Islamic Azad University, Central Tehran Branch, Tehran, Iran

The [notebook](ESC50_MFCC_SVM.ipynb) compares two classical classifiers on the 50 environmental sound categories in ESC-50. Expanding the acoustic feature set and tuning the SVM increased test accuracy from **48.00% to 59.75%**. That is 47 additional correct predictions on the same 400 recordings.

## Results on fold 5

The models trained on official folds 1–4. Fold 5 was held out for testing. These scores describe one test fold, so they should not be compared directly with a five-fold average.

| Experiment | Features | Correct | Accuracy | Weighted F1 | Details |
|---|---:|---:|---:|---:|---|
| Baseline · 50 classes | 44 | 192 / 400 | 48.00% | 0.4607 | [Class scores](results/classification_report_50classes.csv) · [Matrix](results/baseline_matrix.png) |
| Tuned · 50 classes | 170 | 239 / 400 | **59.75%** | **0.5781** | [Class scores](results/classification_report_50classes_improved.csv) · [Matrix](results/tuned_matrix.png) |
| Demo · 8 classes | 44 | 51 / 64 | 79.69% | 0.79 | [Class scores](results/subset_classes.csv) · [Matrix](results/subset_matrix.png) |

The demo uses a custom subset of car horn, dog, door knock, breaking glass, helicopter, keyboard typing, rain and siren. Its smaller label set makes it a separate task. It is also distinct from the official ESC-10 subset.

[Test predictions](results/predictions_50classes_improved.csv) · [Confusion counts](results/confusion_matrix_50classes_improved.csv) · [Metric summary](results/metrics.csv)

The two full classification reports, the prediction table and the confusion counts are original CSV exports. The metric summary and the eight-class report use the precision displayed by the notebook. All six PNGs come from its saved plots.

### What changed between the two 50-class systems?

Both pipelines resample recordings to mono at 22,050 Hz, normalize amplitude, standardize features and use an RBF support vector machine.

- **Baseline.** Twenty MFCC means and twenty standard deviations are combined with mean zero-crossing rate, spectral centroid, bandwidth and rolloff. The SVM uses `C=10` and `gamma="scale"`.
- **Tuned.** The extractor trims silence and summarizes MFCCs, their first and second time derivatives, chroma, spectral contrast and six additional descriptors. Grid search evaluated 30 parameter pairs by rotating validation across folds 1–4. The best setting was `C=10`, `gamma=0.001`, with mean validation macro-F1 of 0.6102. The refitted classifier scored 0.5781 macro-F1 on fold 5.

Both the features and the tuning procedure changed, so the improvement cannot be attributed to either change alone. The gains were uneven. For example, the tuned classifier correctly recognized seven of eight rain clips but missed all eight fireworks clips.

<details>
<summary>View the tuned 50-class confusion matrix</summary>

Rows denote true classes and columns denote predictions.

![Confusion matrix for the 170-feature SVM on ESC-50 fold 5](results/tuned_matrix.png)

</details>

## Check the recorded results

Run the following command at the repository root. It recomputes accuracy and macro-F1 from the 400 held-out predictions and checks the confusion matrix and class scores. With NumPy installed, it also checks the feature archive and its test labels. If present, the metadata is checked against the saved data. No model or audio is loaded.

```bash
python verify_results.py
```

Expected output includes **239/400 correct**, **59.75% accuracy** and **57.8135% macro-F1**. The baseline and demo results appear in the notebook. Individual predictions were exported only for the tuned system.

## Run the demo without the dataset

Use a fresh Python 3.11 or 3.12 environment. From the repository root, run the commands below.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab ESC50_MFCC_SVM.ipynb
```

Run only **section 21**. It looks in `models/` for the available pipelines. Choose a model, upload a clip or record from your microphone. The demo displays the waveform, MFCCs and top three probability estimates. The test metrics use the SVM decision rule, which can differ from ranking probability estimates. Keep `SHARE=False` for local use.

**Model safety.** Only run the model-loading cell with files you trust. [Loading a joblib model can execute code](https://scikit-learn.org/stable/model_persistence.html). The advanced pipeline records scikit-learn 1.8.0. Other package versions were not fully recorded.

## Repository files

| Path | Contents |
|---|---|
| `models/esc50_svm_advanced_50classes.pkl` | Tuned 50-class SVM with 170 input features. Preferred by the full demo. |
| `models/esc50_svm_mfcc_8classes.pkl` | Local eight-class pipeline for the smaller demo, when supplied. |
| `models/esc50_svm_mfcc_50classes.pkl` | Original full-model export, when supplied. Verify its feature count before calling it a baseline. |
| `features/esc50_advanced_features.npz` | 2,000 × 170 matrix `X`, with `y`, `folds` and `filenames`. |
| `data/esc50.csv` | Original dataset metadata when supplied. The audio files are omitted. |
| `results/` | Reports, predictions, confusion counts, summary and plots. |

The original run reassigned the active model before saving the second 50-class file. A file with 170 input features is an advanced pipeline even if it has the baseline filename. Only a pipeline with 44 input features and 50 classes matches the baseline architecture. The published notebook retains the baseline separately for future training.

[Class distribution](results/class_distribution.png) · [Example waveform](results/waveform.png) · [Example MFCCs](results/mfcc.png)

## Train with ESC-50

1. Download [ESC-50](https://github.com/karolpiczak/ESC-50). Put the WAV files in `data/audio/` and metadata in `data/esc50.csv`. Alternatively, set `ESC50_ROOT` to an extracted dataset directory before starting Jupyter. The loader also accepts `meta/esc50.csv` and nested `audio/audio/`.
2. Run sections 2–20 in order, including 15.1. Section 1 is an optional dependency installation shortcut. Confirm a 1,600 / 400 split for the full dataset. Section 15.1 can run independently to train only the tuned model.
3. New exports go to `local_run/`. To use them in section 21, set `MODEL_DIR = Path("local_run")`. Training leaves the published models and results untouched. Running again can replace files inside `local_run/`.

The public notebook retains the recorded evaluation outputs and removes local machine paths, embedded audio and live interface output. The original audio is required for training and browsing built-in samples. It is optional for verifying the results and predicting new recordings.

## Reference

Karol J. Piczak (2015). [ESC: Dataset for Environmental Sound Classification](https://doi.org/10.1145/2733373.2806390). *Proceedings of the 23rd ACM International Conference on Multimedia*. See the [dataset repository](https://github.com/karolpiczak/ESC-50) for attribution and usage terms.
