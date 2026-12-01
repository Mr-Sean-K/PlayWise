# [FAST]   Howard, J. (2022). Practical Deep Learning for Coders [Online course], Lesson 7: Collaborative filtering. fast.ai. https://course.fast.ai/
# [FASTAI] Howard, J. & Gugger, S. (2020). fastai: A Layered API for Deep Learning. Information, 11(2), 108.
# [KOREN]  Koren, Y., Bell, R. & Volinsky, C. (2009). Matrix Factorization Techniques for Recommender Systems. IEEE Computer, 42(8), 30-37.

from fastai.torch_core import Module, set_seed
from fastai.layers import Embedding, sigmoid_range
from fastai.collab import CollabDataLoaders, collab_learner
from fastai.learner import Learner
from fastai.losses import MSELossFlat
import pandas as pd
import numpy as np
from torch import nn

# column names from training table

USER = "user_id"
GAME = "app_id"
TARGET = "engagement"

# factors that influence model function [FAST]

N_FACTORS = 50 # embedding size used in the course 
Y_RANGE = (0, 5.5) # top slightly above the max score, since a sigmoid never reaches its upper limit 
BATCH_SIZE = 64 # batch size 
VALID_PCT = 0.2 # proportion of the data to use for validation
SEED = 42 # fixed seed so results can be recreated
LEARNING_RATE = 5e-3 # learning rate used in the course
WEIGHT_DECAY = 0.1 # weight decay used in the course 
EPOCHS = 5 # number of passes through the training data


# matrix factorisation model with user and game embeddings and biases.
class DotProductBias(Module):

    # prediction = user bias + item bias + user factors · item factors which follows the "biased matrix factorisation" model in [KOREN]

    # Embedding = lookup table of learned vectors, one row per user/game [FAST].
    # fastai's Embedding adds its own weight initialisation [FASTAI].
    def __init__(self, numUsers, numItems, numFactors=N_FACTORS, yRange=Y_RANGE):
        self.userFactors = Embedding(numUsers, numFactors)
        self.userBias = Embedding(numUsers, 1)
        self.gameFactors = Embedding(numItems, numFactors)
        self.gameBias = Embedding(numItems, 1)
        self.yRange = yRange

    def forward(self, x):
        # x is a 2D array of user-game pairs where each row contains a user ID and a game ID [FAST]
        users = self.userFactors(x[:, 0])
        games = self.gameFactors(x[:, 1])
        result = (users * games).sum(dim=1, keepdim=True) # dot product = taste profile from multiplying vector elements together and summing the result [FAST]
        result += self.userBias(x[:, 0]) + self.gameBias(x[:, 1]) # add biases - each bias is one learned number per user/game [FAST]
        return sigmoid_range(result, *self.yRange)

# make data loaders for training and validation sets from a ratings DataFrame
def makeDLs(ratings: pd.DataFrame, validPct=VALID_PCT, seed=SEED, bs=BATCH_SIZE):

    # convert user and game IDs to strings to match the data type expected by fastai
    ratings = ratings[[USER, GAME, TARGET]].astype({USER: str, GAME: str, TARGET: "float32"})

    # makes a random validation split and turns ids into int codes used to index the embedding tables [FAST]
    return CollabDataLoaders.from_df(ratings, user_name=USER, item_name=GAME, rating_name=TARGET, valid_pct=validPct, seed=seed, bs=bs)


# train the dot product bias model
def trainDotProductBias(dls, numFactors=N_FACTORS, epochs=EPOCHS, lr=LEARNING_RATE, wd=WEIGHT_DECAY):

    set_seed(SEED, reproducible=True)

    numUsers = len(dls.classes[USER]) # number of unique users in the training set
    numGames = len(dls.classes[GAME]) # number of unique games 

    model = DotProductBias(numUsers, numGames, numFactors)
    learn = Learner(dls, model, loss_func=MSELossFlat())
    learn.fit_one_cycle(epochs, lr, wd=wd)
    return learn

# train fastais built-in collaborative filtering model
def trainCollabLearner(dls, epochs=EPOCHS, lr=LEARNING_RATE, wd=WEIGHT_DECAY):

    set_seed(SEED, reproducible=True)

    learn = collab_learner(dls, n_factors=N_FACTORS, y_range=Y_RANGE)
    learn.fit_one_cycle(epochs, lr, wd=wd)
    return learn


def rmse(learn) -> float:
    return learn.validate()[0] ** 0.5 # validate()[0] returns the validation loss, which is mean squared error here [FAST]

# predicted engagement scores for a given user and a list of games
def score(learn, user, appIDs) -> np.ndarray:

    pairs = pd.DataFrame({USER: str(user), GAME: [str(a) for a in appIDs]})
    dl = learn.dls.test_dl(pairs) # turn ids into codes and split data into batches [FASTAI]
    preds = learn.get_preds(dl=dl)[0] # run the model, get only predictions and ignore targets
    return preds.squeeze(-1).numpy()

# recommend candidate games with highest predicted engagement first
# returns (appID, score) pairs
def recommend(learn, user, appIDs) -> list:
    
    learnedGames = learn.dls.classes[GAME].o2i # lookup of games model was trained on, unknown games are skipped for content-based model
    candidateGames = [str(a) for a in appIDs if str(a) in learnedGames]
    scores = score(learn, user, candidateGames)

    pairs = list(zip(candidateGames, scores.tolist()))
    pairs.sort(key=lambda pair: pair[1], reverse=True) # sort by score, highest first

    return pairs

# games with learned factors most similar to the given game ("Embedding distance") [FAST]
def similarGames(learn, appID, k=10) -> list:
    
    gameFactors  = learn.model.gameFactors.weight # learned factors per game
    idx = learn.dls.classes[GAME].o2i[str(appID)] 
    distances = nn.CosineSimilarity(dim=1)(gameFactors, gameFactors[idx][None]) # cosine similarity of all games compared to the given game
    topk = distances.argsort(descending=True)[1:k+1] # top k, skipping [0] which is the given game

    return [learn.dls.classes[GAME][i] for i in topk]
