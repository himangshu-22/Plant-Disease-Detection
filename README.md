Plant Disease Detection
=======================

[![Open live demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://himangshu-plant-disease-detection.streamlit.app/)

A Python and Streamlit dashboard for screening apple, grape, potato and tomato leaves. The dashboard shows a leaf photo alongside the model’s prediction and the three highest class scores.

Try the demo
------------

1. Open the [live dashboard](https://himangshu-plant-disease-detection.streamlit.app/) and select **Try a sample**.
2. Choose **Apple Healthy** and click **Analyse leaf**.
3. Switch to **Apple Scab** and click **Analyse leaf** again. Compare both predictions under **Recent results**.

You can also try **Potato Early Blight** and **Tomato Bacterial Spot**, or select **Upload my own** to test a new photo. You do not need to download a dataset.

The four examples were selected for demonstration. They show how the app works. Measuring accuracy requires a separate, representative set of labelled photos.

Features
--------

- Preview a JPEG or PNG image and check its dimensions.
- Get a warning if the photo is small or contains very little green.
- Compare the top three predictions and expand **All classes** to view all 21 scores.
- Review the last 10 distinct photos analysed in the current session.
- Download a JSON report with the image ID, prediction and class scores.

Tech stack
----------

- Python and Streamlit for the web application
- Pillow and NumPy for image processing
- TensorFlow and Keras for feature extraction
- Scikit-learn and Joblib for classification and model loading
- Hugging Face Hub for model hosting

<!--
To include your screenshots, add the three images to the screenshots folder using the filenames below.
Then remove these instructions and the surrounding comment markers.

Application Screenshots
-----------------------

**Main Dashboard**

![Dashboard with the sample selector](screenshots/dashboard.png)

**Leaf Analysis**

![Leaf preview and top three model scores](screenshots/prediction.png)

**Recent Results**

![Prediction history for multiple leaf photos](screenshots/history.png)
-->

Run locally
-----------

Clone the repository and open the project folder.

```bash
git clone https://github.com/himangshu-22/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

**Windows Command Prompt**

```bat
py -3.11 -m venv .venv311
.venv311\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**macOS and Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal. Keep `scaler.pkl` and `label_encoder.pkl` beside `app.py`. On the first prediction, the app downloads the [trained classifier](https://huggingface.co/himangshu-22/Plant-Disease-Detection-Model) if `plant_hybrid_stacking.pkl` is missing. It may also download pretrained network weights.

How predictions work
--------------------

The app resizes each photo to 224 × 224 pixels. ResNet50, DenseNet121 and MobileNetV2 each extract features from the image. The app combines and scales those features, then passes them to a stacking classifier. The classifier receives image features only. The sample filename supplies the dropdown label.

Limitations
-----------

- The classifier chooses among 21 classes. An unsupported crop can still receive a high score.
- The colour check can flag yellow or brown leaves and can miss unrelated green objects.
- A high score for one photo cannot establish the health of a whole plant. Confirm suspected disease with an agricultural specialist before choosing treatment.

Project credits
---------------

[Himangshu Das](https://github.com/himangshu-22) maintains this dashboard and demo. It builds on the existing classification pipeline credited to Hia Kalita in the repository history.
