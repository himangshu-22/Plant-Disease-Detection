Plant Disease Detection Using Hybrid CNN and Stacking Ensemble
==============================================================

[Open the live demo](https://himangshu-plant-disease-detection.streamlit.app/) · [Current dashboard and screenshots](https://github.com/himangshu-22/Plant-Disease-Detection/tree/main/screenshots) · [Trained model](https://huggingface.co/himangshu-22/Plant-Disease-Detection-Model)

This branch contains the upload-based Streamlit dashboard. For the version with built-in sample photos, see [main](https://github.com/himangshu-22/Plant-Disease-Detection/tree/main).

The app combines features from ResNet50, DenseNet121 and MobileNetV2 and uses an existing stacking classifier to predict leaf conditions. The classifier credit is preserved in [app.py](app.py).

Technologies Used
-----------------

- Python
- TensorFlow
- Keras
- Scikit-learn
- NumPy
- Joblib
- Pillow
- Streamlit
- Hugging Face Hub

Dataset
-------

The training pipeline uses PlantVillage and PlantDoc images. Dataset preparation, augmentation, balancing and splitting were carried out before training.

The datasets and extracted feature files are not included in this repository due to their large size.

Methodology
-----------

1. Collection and preprocessing of leaf images.
2. Feature extraction using ResNet50, DenseNet121 and MobileNetV2.
3. Combination of extracted features.
4. Feature scaling.
5. Classification using a stacking ensemble model.
6. Disease prediction through the Streamlit application.

Application Features
--------------------

- Upload leaf images in JPG, JPEG or PNG format.
- Basic leaf image validation using green pixel ratio.
- Plant disease prediction.
- Display of class probabilities.
- Automatic model downloading from Hugging Face when the local model is unavailable.

Trained Model
-------------

The trained stacking ensemble model is approximately 405 MB. Due to GitHub's file size limit, the model is hosted separately on Hugging Face.

Model link:

https://huggingface.co/himangshu-22/Plant-Disease-Detection-Model

Model file: `plant_hybrid_stacking.pkl`

The application uses the local model if it is available. Otherwise, it downloads the model from Hugging Face.

Project Structure
-----------------

```text
Plant-Disease-Detection/
├── app.py
├── aug.py
├── train.py
├── trainn.py
├── labelscsv.py
├── split_dataset.py
├── splitcount.py
├── label_encoder.pkl
├── scaler.pkl
├── pca.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

How to Run the Project
----------------------

Clone the repository:

```bash
git clone --branch live-demo https://github.com/himangshu-22/Plant-Disease-Detection.git
```

Open the project directory:

```bash
cd Plant-Disease-Detection
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

An internet connection is required during the first run if the trained model and pretrained CNN weights are not available locally.

The project was developed and tested locally using Python 3.10.11.


Future Scope
------------

- Improve disease classification performance.
- Reduce model size and prediction time.
- Include more plant species and disease categories.
- Improve leaf image validation.

Limitations
-----------

A high score describes a single image and does not establish overall model accuracy. Confirm suspected disease with an agricultural specialist before choosing treatment.
