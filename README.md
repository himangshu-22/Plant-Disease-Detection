Plant Disease Detection
=======================

Screen a leaf photo from an **apple, grape, potato or tomato** plant. The Streamlit dashboard shows the photo beside the model’s three highest scores, so you can compare possible matches at a glance.

[![Open live demo](https://img.shields.io/badge/Open%20live%20demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://himangshu-plant-disease-detection.streamlit.app/)

[Trained model](https://huggingface.co/himangshu-22/Plant-Disease-Detection-Model) · [Sample photos](sample_images/) · [Dashboard code](app.py)

Try the demo
------------

1. Open the [live dashboard](https://himangshu-plant-disease-detection.streamlit.app/) and select **Try a sample**.
2. Choose **Apple Healthy** and click **Analyse leaf**.
3. Repeat with **Apple Scab**, then scroll to **Recent results** to compare the two predictions.

You can also try **Potato Early Blight** or **Tomato Bacterial Spot**. To test your own photo, select **Upload my own** and choose a JPEG or PNG up to 10 MB and 20 megapixels. No dataset download is required.

![Dashboard showing an apple leaf beside its three highest model scores](screenshots/dashboard.png)

Reading the results
-------------------

In the example above, the model gave **Apple healthy** a score of **99.4%**. That score applies to a single photo. The four demo images were selected to illustrate the workflow. Measuring accuracy requires a separate, representative set of labelled photos.

| Prediction details | Session history |
| --- | --- |
| ![Ranked scores for the apple leaf](screenshots/prediction.png) | ![Recent results with image ID, prediction and highest score](screenshots/history.png) |
| Expand **All classes** to compare all 21 scores. | **Recent results** keeps the last 10 distinct images in this session. |

Choose **Save result · JSON** to download the image ID, predicted label and all class scores. The app identifies images by their file contents, so renaming a photo does not create a duplicate entry.

Supported crops
---------------

The classifier covers **21 classes**. Each crop has a healthy class in addition to the conditions listed below.

| Crop | Classes | Conditions |
| --- | ---: | --- |
| Apple | 4 | Black rot, rust, scab |
| Grape | 4 | Black rot, Esca (black measles), leaf blight (Isariopsis leaf spot) |
| Potato | 3 | Early blight, late blight |
| Tomato | 10 | Bacterial spot, early blight, late blight, leaf mould, mosaic virus, Septoria leaf spot, target spot, two-spotted spider mites, yellow leaf virus |

**Screening limits.** The model always chooses among these classes, even for an unfamiliar crop. The app warns about small images and photos with little green, but those checks cannot confirm that the subject is a leaf. Confirm suspected disease with a local agricultural specialist before choosing treatment.

How it works
------------

The sample filename supplies the dropdown label. Only the image pixels go into the prediction pipeline.

| Step | What happens |
| --- | --- |
| Prepare the photo | Pillow corrects orientation and converts the photo to RGB. The app resizes it to 224 × 224 pixels. |
| Extract features | TensorFlow and Keras run ResNet50, DenseNet121 and MobileNetV2. Each network receives its own preprocessed copy of the image. |
| Classify | NumPy combines the three feature vectors. A fitted scaler transforms the combined features before the stacking classifier makes its prediction. |
| Display the result | The label encoder converts class IDs into names. Streamlit displays the prediction and ranks the scores for comparison. |

Run locally
-----------

Use **Python 3.11** with the versions in [requirements.txt](requirements.txt). First, clone the repository.

```bash
git clone https://github.com/himangshu-22/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

**Windows · Command Prompt**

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

Open the local URL printed in the terminal. Keep `scaler.pkl` and `label_encoder.pkl` beside `app.py`.

**First prediction.** If `plant_hybrid_stacking.pkl` is missing, the app downloads it from [Hugging Face](https://huggingface.co/himangshu-22/Plant-Disease-Detection-Model). Keras may also download the ImageNet weights. The app caches the models for subsequent predictions.

Credits
-------

[Himangshu Das](https://github.com/himangshu-22) maintains this Streamlit dashboard and live demo. The dashboard builds on Hia Kalita’s classification pipeline.
