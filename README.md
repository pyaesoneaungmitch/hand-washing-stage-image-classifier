# Handwashing Stage Image Classifier

A machine learning image classification project that recognises the 8 stages of handwashing using transfer learning with MobileNetV2.

## Overview

This project was developed as part of my AI module and focuses on using computer vision to classify images of handwashing steps. The aim was to train a model that can look at an image and predict which stage of the handwashing process it belongs to.

The project uses a large image dataset, preprocessing, label cleaning, transfer learning, data augmentation, and model evaluation. I also used Cleanlab to identify mislabeled or confusing images before training the final model, which helped improve the quality of the dataset.

This project gave me practical experience with real-world machine learning challenges such as noisy labels, image preprocessing, model optimisation, and performance evaluation.

## Project Motivation

Handwashing is a simple but important hygiene practice, especially in healthcare, food preparation, education, and public health environments. However, checking whether each step is performed correctly can be difficult if it relies only on human observation.

This project explores how image classification could support hygiene training by automatically recognising different handwashing stages from images. While this is not a production-ready healthcare system, it demonstrates how machine learning can be used as a foundation for visual step recognition and training support.

## Dataset

The dataset contained **8,538 images** across **8 handwashing stages**. Each stage had approximately **1,067 images**, making the dataset well-balanced.

The images were organised into 8 folders, with each folder representing one handwashing stage.

The full dataset is not included in this repository due to size limitations. Only selected sample images or result screenshots may be included for demonstration purposes.

## Preprocessing

Before training the model, several preprocessing steps were applied:

* Images were resized to **224×224 pixels** to match the expected input size of MobileNetV2.
* Unsupported image formats, such as `.heic`, were excluded.
* Image data was normalised to make it more suitable for model training.
* The dataset was split into training and testing sets using a **70:30 ratio**.
* Stratified splitting was used to keep the class distribution balanced across the training and testing sets.

The final split contained approximately:

* **5,976 training images**
* **2,562 testing images**

## Label Cleaning with Cleanlab

One of the important parts of this project was handling possible label errors in the dataset.

I used **Cleanlab** to detect images that were likely to be mislabeled or visually ambiguous. This is important because incorrect labels can confuse the model during training and reduce performance.

Cleanlab detected **781 possible label issues** across the dataset.

Label issues found by stage:

| Stage   | Possible Label Issues |
| ------- | --------------------: |
| Stage 1 |                    69 |
| Stage 2 |                   174 |
| Stage 3 |                    59 |
| Stage 4 |                   242 |
| Stage 5 |                    67 |
| Stage 6 |                    45 |
| Stage 7 |                   104 |
| Stage 8 |                    21 |

After identifying these images, the mislabeled or confusing samples were removed from the training data before training the improved model.

## Model Architecture

The project uses **MobileNetV2** as the base model.

MobileNetV2 was chosen because it is a lightweight and efficient convolutional neural network that performs well on image classification tasks. Instead of training a deep model from scratch, I used transfer learning with MobileNetV2 pretrained on ImageNet.

The original classification head was removed and replaced with custom layers for this 8-class handwashing classification task.

The model included:

* MobileNetV2 base model
* Global Average Pooling layer
* Dropout layer
* Dense layers with ReLU activation
* Batch Normalisation
* Final Dense layer with Softmax activation for 8 classes

## Training Process

The first model was trained as a baseline to understand the starting performance. This baseline model achieved around **48% accuracy**.

After that, I improved the model using:

* Cleaned training data
* Data augmentation
* Validation split
* Early stopping
* Learning rate reduction
* Transfer learning with MobileNetV2

Data augmentation included transformations such as rotation, shifting, shearing, zooming, and horizontal flipping. This helped the model learn more general patterns instead of memorising the training images.

## Results

The final model achieved the following performance on the test set:

| Metric             |  Score |
| ------------------ | -----: |
| Accuracy           |  78.3% |
| Weighted Precision | 0.7820 |
| Weighted Recall    | 0.7830 |
| Weighted F1-Score  | 0.7814 |

The model was also tested on 10 new unseen images. It correctly predicted **9 out of 10 images**, showing that the model was able to make useful predictions outside the original training set.

The test set accuracy of **78.3%** is the main result I would use to represent the model’s performance, as it gives a more realistic view of how the model performs on unseen data.

## Real-World Application Potential

This project has potential applications in hygiene training and visual learning systems.

For example, a similar system could be developed into a tool that helps users practise proper handwashing by checking whether they are performing the correct steps. This could be useful in:

* Healthcare training
* Food safety training
* School hygiene education
* Public health awareness tools
* Workplace hygiene compliance training

In a real-world version, the system could be connected to a web or mobile application where users upload an image, and the model predicts the handwashing stage. It could also provide feedback if a stage appears to be missing or incorrect.

However, this project is still an experimental academic prototype. To be used in real environments, it would need a larger and more diverse dataset, stronger testing, better explainability, and careful validation under different lighting, camera angles, backgrounds, and hand positions.

## Technologies Used

* Python
* TensorFlow / Keras
* MobileNetV2
* Cleanlab
* Scikit-learn
* OpenCV
* NumPy
* Matplotlib
* Seaborn
* Google Colab Pro

## Project Structure

```text
handwashing-stage-image-classifier/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── handwashing_classifier.ipynb
│
├── images/
│   └── result screenshots and charts
│
└── sample_images/
    └── selected sample images
```

## Key Learning Outcomes

Through this project, I gained practical experience in:

* Building an image classification pipeline
* Working with a large image dataset
* Using transfer learning with a pretrained CNN model
* Cleaning noisy labels with Cleanlab
* Applying data augmentation
* Evaluating model performance with classification metrics
* Testing model predictions on unseen images
* Understanding the gap between academic prototypes and real-world AI systems

## Limitations

Although the final model achieved useful results, there are still some limitations:

* Some handwashing stages look visually similar, which can make classification difficult.
* The dataset may not represent every real-world environment.
* Lighting, camera angle, background, and hand position can affect prediction quality.
* The model was tested as an academic prototype, not as a deployed production system.
* More diverse data would be needed before using this in a real hygiene monitoring tool.

## Future Improvements

Possible future improvements include:

* Training with a larger and more diverse dataset
* Testing other models such as EfficientNet or ResNet
* Fine-tuning more layers of MobileNetV2
* Adding Grad-CAM visualisations to explain model predictions
* Building a simple web app for image upload and prediction
* Improving classification between visually similar handwashing stages
* Saving and deploying the model for real-time inference

## Author

**Pyae Sone Aung(Mitch)**
BSc(hons) Applied Computing
University of Huddersfield
