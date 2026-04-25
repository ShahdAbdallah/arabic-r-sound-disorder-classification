# Classification of Arabic /r/ Sound Disorders Using Machine Learning

## Overview

This project focuses on the automatic classification of pronunciation disorders of the Arabic /r/ phoneme when it appears at the beginning of words.

The system analyzes speech recordings and classifies them into pronunciation categories using acoustic feature extraction and machine learning models.

The project is motivated by the need to support early diagnosis of Arabic articulation disorders using automated speech processing tools.

## Problem Definition

The Arabic /r/ sound is commonly mispronounced by children. Errors may include substitution, omission, distortion, or addition.

Traditional diagnosis usually depends on speech-language pathologists. Although effective, manual diagnosis can be time-consuming and subjective.

This project builds a machine learning-based system to classify Arabic /r/ pronunciation disorders from speech recordings.

## Classification Tasks

The system supports two classification settings.

### Five-Class Classification

The five pronunciation categories are:

- Correct pronunciation
- Substitution with /gh/
- Substitution with /l/
- Omission
- Addition

### Binary Classification

The binary task groups samples into:

- Normal
- Abnormal

## Methodology

The system consists of three main stages:

1. Audio preprocessing
2. Acoustic feature extraction
3. Machine learning classification

## Audio Preprocessing

Each audio recording is processed using the following steps:

- Resampling to 8000 Hz
- Amplitude normalization
- Silence trimming
- Padding or cropping to a fixed duration

These steps ensure that all audio samples are prepared consistently before feature extraction.

## Feature Extraction

Several acoustic features are extracted from each speech sample.

### Extracted Features

- Root Mean Square (RMS) Energy
- Zero Crossing Rate (ZCR)
- Pitch statistics
- MFCC coefficients
- Delta MFCC coefficients
- Delta-Delta MFCC coefficients

MFCC-based features are used because they are widely applied in speech recognition and speech disorder classification tasks.

## Machine Learning Models

The project evaluates several machine learning models.

### Support Vector Machine

A linear SVM is used for classification after feature standardization.

### Random Forest

A Random Forest classifier is trained using handcrafted acoustic features.

Configuration:

- 500 decision trees
- Maximum depth of 20

### XGBoost

XGBoost is used as a gradient boosting classifier.

Configuration:

- 100 estimators
- Maximum depth of 3

## Reported Results

According to the project paper, the following results were achieved:

| Model | Task | Accuracy |
|---|---:|---:|
| GMM-UBM | Five-Class | 78.00% |
| GMM-UBM | Binary | 83.75% |
| SVM + I-Vector | Five-Class | 80.00% |
| SVM + I-Vector | Binary | 87.25% |
| Random Forest | Five-Class | 63.50% |
| XGBoost | Five-Class | 61.25% |

The best performance was achieved by the SVM + I-Vector model in the binary classification task, with an accuracy of 87.25%.

## Dataset Structure

The code expects the dataset to be organized in folders by class.

Example for five-class classification:

```text
dataset/
│
├── correct/
├── gh_substitution/
├── l_substitution/
├── omission/
├── addition/