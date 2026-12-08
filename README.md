# IPL Win Probability Predictor

A small ML project that tells you the chances of the chasing team winning an IPL match, based on the current situation in the second innings.

You enter the target, current score, overs done and wickets lost, and it gives a win probability for both teams.

## How it works

1. Took ball-by-ball and match data of IPL matches.
2. Cleaned it (renamed old franchises, kept current teams, removed matches with no result).
3. Worked out the target for each match from the first innings.
4. For every ball of the second innings, calculated:
   - runs left
   - balls left
   - wickets left
   - required run rate
5. Label is 1 if the chasing team won, 0 if not.
6. Trained a Logistic Regression model (teams and city are one-hot encoded).
7. Built a small Streamlit app on top of it.

## Dataset

IPL Complete Dataset (Kaggle, data from Cricsheet):
https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020

The CSV files are not in this repo because of their size. Download `matches.csv` and `deliveries.csv` from the link above and keep them in the project folder.

## Files

- `train.py` - cleans the data, trains the model, saves `model.pkl` and `info.pkl`
- `app.py` - Streamlit app
- `requirements.txt` - libraries needed

## How to run

```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Results

Accuracy: 0.8097567859999059
Log loss: 0.4061312641352076
ROC-AUC: 0.8947423591479089




## Limitations

- The model only looks at the scoreboard. It knows nothing about players, pitch, toss or dew.
- I split the data randomly, so balls from the same match can end up in both train and test. This probably makes the results look a bit better than they really are. Splitting by match would be fairer.
- Only the second innings is covered.

## Things I want to try next

- Split train and test by match
- Compare with Random Forest
- Plot win probability over a real match, over by over
- Deploy the app online
