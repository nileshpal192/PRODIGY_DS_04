#TASK 04
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import re
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

df = pd.read_csv("twitter_training.csv", encoding='utf-8')
print("Dataset loaded successfully.\n")

print(df.head())
print("\nColumn Names:")
print(df.columns)

text_column = 'text' if 'text' in df.columns else df.columns[-1]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df['clean_text'] = df[text_column].apply(clean_text)
print("\nText cleaned.\n")

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

df['Sentiment'] = df['clean_text'].apply(get_sentiment)
print("Sentiment analysis completed.\n")

sentiment_counts = df['Sentiment'].value_counts()
print("Sentiment Distribution:\n", sentiment_counts)

plt.figure(figsize=(6,4))
sns.countplot(x='Sentiment', data=df, order=['Positive','Negative','Neutral'], palette='coolwarm')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.show()

plt.figure(figsize=(5,5))
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%',
        startangle=140, colors=['green','red','gold'])
plt.title("Sentiment Percentage")
plt.tight_layout()
plt.show()

def show_wordcloud(sentiment, color_map):
    text = " ".join(df[df['Sentiment'] == sentiment]['clean_text'])
    if text.strip():
        wc = WordCloud(width=800, height=400, background_color='white',
                       colormap=color_map, max_words=100).generate(text)
        plt.figure(figsize=(8,4))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(f"Word Cloud for {sentiment} Tweets")
        plt.tight_layout()
        plt.show()

show_wordcloud("Positive", "Greens")
show_wordcloud("Negative", "Reds")
show_wordcloud("Neutral", "gray")

df['text_length'] = df['clean_text'].apply(lambda x: len(x.split()))

plt.figure(figsize=(6,4))
sns.histplot(df['text_length'], kde=True, bins=30)
plt.title("Tweet Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
sns.barplot(x='Sentiment', y='text_length', data=df, estimator=np.mean,
            order=['Positive','Negative','Neutral'], palette='coolwarm')
plt.title("Average Tweet Length by Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Length")
plt.tight_layout()
plt.show()

pivot = pd.pivot_table(df, values='clean_text', index='Sentiment',
                       columns='text_length', aggfunc='count', fill_value=0)

plt.figure(figsize=(12,4))
sns.heatmap(pivot, cmap="coolwarm")
plt.title("Heatmap: Sentiment vs Tweet Length")
plt.tight_layout()
plt.show()

df['polarity'] = df['clean_text'].apply(lambda x: TextBlob(x).sentiment.polarity)

plt.figure(figsize=(6,4))
sns.scatterplot(x='polarity', y='text_length', hue='Sentiment', data=df,
                palette='coolwarm')
plt.title("Polarity vs Tweet Length")
plt.xlabel("Polarity Score")
plt.ylabel("Tweet Length")
plt.tight_layout()
plt.show()

def plot_top_words(sentiment, color):
    words = " ".join(df[df['Sentiment'] == sentiment]['clean_text']).split()
    common_words = Counter(words).most_common(20)
    words_list, freq = zip(*common_words)
    plt.figure(figsize=(8,4))
    sns.barplot(x=list(freq), y=list(words_list), color=color)
    plt.title(f"Top 20 Words in {sentiment} Tweets")
    plt.xlabel("Frequency")
    plt.ylabel("Words")
    plt.tight_layout()
    plt.show()

plot_top_words("Positive", "green")
plot_top_words("Negative", "red")
plot_top_words("Neutral", "gray")

df.to_csv("Twitter_Sentiment_Results.csv", index=False)
print("Results saved as 'Twitter_Sentiment_Results.csv'")
print("Process completed.")
