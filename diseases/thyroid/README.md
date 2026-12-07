# Thyroid (UCI ann-thyroid)

Screening aid: classifies a record as normal or abnormal. Not a medical diagnosis.
Status: done. Single RandomForest (fusion was tested and did not help).

## Data
UCI "Thyroid Disease" (ann-thyroid). `src/clean_thyroid.py` removes exact duplicates and builds the binary target;
the cleaned files are in `data/`. Raw files: https://archive.ics.uci.edu/dataset/102/thyroid+disease
Inputs are normalised values, and UCI does not document the scaling.

## Results
- Test (threshold 0.65): ROC-AUC 0.9985, PR-AUC 0.970, recall 0.964, precision 0.941. Tables are in `results/`.
- Cross-validation: RandomForest PR-AUC 0.9945; soft voting 0.9937; stacking 0.9919. Fusion gave no gain, so the single model was kept.
- Without TSH the model drops to about 0.59 PR-AUC: the label is closely tied to TSH and T4 measurements, so high scores reflect an easy benchmark.

## Use
    from thyroid_predictor import ThyroidPredictor
    p = ThyroidPredictor("../models/thyroid_model_bundle.joblib")
    p.predict({...21 feature values...})

The bundle was built with scikit-learn 1.6.1 (see `results/metadata.json`); load it with the same version.