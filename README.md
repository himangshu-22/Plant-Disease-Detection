# Plant disease screening

Upload a JPEG or PNG of one leaf and select **Analyse leaf**. The dashboard displays the classifier's decision alongside the three highest class scores. Expand the table for all scores or download a JSON report.

## Run on Windows

From the project folder in CMD, with the existing virtual environment installed, run

```bat
.venv\\Scripts\\python.exe -m streamlit run app.py
```

For a new environment, first run

```bat
py -3.11 -m venv .venv
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

Keep the original scaler.pkl and label\_encoder.pkl beside app.py. The app uses plant\_hybrid\_stacking.pkl locally when available and otherwise downloads it from the [model repository](https://huggingface.co/Hiakalita-77/Plant-Disease-Detection-Model). The first run may also download ImageNet weights. Only run with trusted model files because loading pickle files can execute code.

## How it works

ResNet50, DenseNet121 and MobileNetV2 each process a 224 × 224 version of the photo. The app combines their feature vectors, applies the fitted scaler and passes the result to a stacking classifier. It decodes the prediction separately and maps each score using the classifier's class order before sorting.

## Dashboard changes

* Preview with orientation correction, dimensions and a 20 megapixel limit.
* Warnings for low resolution and little green colour. These checks cannot verify that the subject is a leaf.
* Ranked scores, a full table and a JSON export with an image fingerprint, prediction and scores from 0 to 1.
* Session history for ten distinct images. Uploading the same photo restores its result while retained. Clear results removes the session records.

## Quick check

Analyse two different images. Confirm that each report matches its displayed prediction and the scores are in descending order. Reopen the first photo, check that its result returns, then clear the history.

## Scope and credits

This dashboard adapts [Hia Kalita’s original project](https://github.com/hiakalita-77/Plant-Disease-Detection). The feature extraction, classifier, training work and model assets come from that project. This revision changes the interface and reporting. It does not retrain or independently benchmark the model.

An unrelated image can still receive a high score. Confirm suspected disease with a local agricultural specialist before choosing treatment.

