🌐 Task-04 — Sentiment Analysis on Social Media Data

This repository contains Task-04 of my Data Science Internship at Prodigy InfoTech.
The purpose of this task is to analyze and visualize sentiment patterns from social media text data to understand public perceptions about specific topics, brands, or events.

🎯 Task Objective

The primary objective of this task is to perform Sentiment Analysis and extract insights related to:

Public opinions

Emotional tone

Attitudes toward a topic or brand

By processing and analyzing social media text, sentiments are classified into:
✔ Positive
✔ Negative
✔ Neutral

📁 Sample Dataset

A sample dataset for this task is available here:
🔗 Dataset Link: https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%204

The dataset typically consists of social media posts (such as tweets) along with corresponding sentiment labels.

🧪 Steps Performed in This Task

⿡ Importing Libraries & Loading Data

Loaded the dataset using Pandas

Viewed the structure using .head() and .info()

Checked for missing values

⿢ Text Preprocessing

Performed various cleaning steps to prepare the raw text for analysis:

Removing URLs

Removing hashtags, mentions, and symbols

Converting text to lowercase

Removing stopwords

Tokenization

Lemmatization or stemming

⿣ Sentiment Label Encoding

Converted sentiment labels (Positive, Negative, Neutral) into numerical form, if required

⿤ Sentiment Modeling

Built sentiment classifiers using techniques such as:

Logistic Regression / Naive Bayes / SVM
or

VADER, a rule-based sentiment analyzer

⿥ Visualization of Sentiment Trends

Generated meaningful visualizations including:

Bar charts of sentiment counts

Pie charts showing sentiment distribution

WordClouds of frequently used words

Time-based sentiment trends (if timestamps were available)

⿦ Insights & Interpretation

Identified key insights such as:

The dominant sentiment in the dataset

Overall public perception

Common words strongly associated with each sentiment

📊 Expected Output

The final analysis produces:
✔ Sentiment distribution visualizations
✔ A cleaned and processed dataset
✔ A trained sentiment classifier (optional)
✔ Visual outputs such as bar charts and word clouds
✔ Insights summarizing public opinion

🛠 Technologies Used

Python

Pandas, NumPy

NLTK / TextBlob / VADER

Scikit-learn

Matplotlib, Seaborn, WordCloud
