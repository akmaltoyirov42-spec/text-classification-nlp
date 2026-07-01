# text classification (NLP)

my first proper **NLP** project. it takes the text of a forum/newsgroup post and predicts its topic. i used four clearly different topics so the problem is easy to reason about:

- computer graphics
- hockey
- space
- middle-east politics

the main thing i wanted to learn: how do you turn **text into numbers** a model can use? the answer is TF-IDF, and it turns out you can get really good results with that + a simple classifier, no deep learning needed. the dataset ships with scikit-learn so there's nothing to download.

## results

| model | accuracy | macro-F1 |
|---|---|---|
| Naive Bayes | 0.911 | 0.911 |
| **Logistic Regression** | **0.913** | **0.914** |

~91% on 4 topics with just TF-IDF + a linear model.

## what the notebook covers

1. load the posts (headers/footers stripped so the model learns from real text, not metadata)
2. **TF-IDF** — turning each post into a vector, and *why* it down-weights common words
3. train Naive Bayes + Logistic Regression
4. confusion matrix — where it gets confused (space vs graphics overlap a bit)
5. the top words per topic — a sanity check that it learned something real
6. test it on my own made-up sentences

## the model actually makes sense

the top words it learned per topic:

- **space** → nasa, launch, orbit, moon, earth
- **hockey** → hockey, nhl, team, players, season
- **graphics** → graphics, image, file, program
- **mideast** → israel, israeli, armenian, turkish, arab

that's the best part — you can literally see it learned the topics, not random noise.

## run it

```bash
git clone https://github.com/akmaltoyirov42-spec/text-classification-nlp.git
cd text-classification-nlp
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

## what's next

- add bigrams (`ngram_range=(1,2)`) so it catches phrases like "power play"
- wrap the vectorizer + model in a `Pipeline` so it's one clean object
- try all 20 newsgroup categories (harder — lots of them overlap)
- swap TF-IDF for word embeddings and compare
