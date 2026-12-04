# engagement.py - turns achievement unlocks into engagement ratings (0-5) for collab.py.
#
# Sources
# [FAST]    Howard, J. (2022). Practical Deep Learning for Coders [Online course], Lesson 7: Collaborative filtering. fast.ai. https://course.fast.ai/
# [COOPER]  Cooper et al. (2018). arXiv:1808.05988. Attainment rating: A = (1/N_g) * sum over unlocked achievements of (1 - p_a).
# [ZHANG]   Zhang (2025a). Engagement ranked as a percentile within each game.
# [HE]      He, X., Liao, L., Zhang, H., Nie, L., Hu, X. & Chua, T.-S. (2017). Neural Collaborative Filtering. WWW '17.
#           Unobserved items sampled uniformly as negatives, 4 per observed item.
# [PANDAS]  pandas documentation: GroupBy.rank (pct=True, method="average").

import pandas as pd
import numpy as np
import sys

# column names from training table, same as collab.py
USER = "user_id"
GAME = "app_id"
TARGET = "engagement"

MAX_SCORE = 5 # [FAST] ratings run 0-5; collab.py uses y_range=(0, 5.5)
SEED = 42 # same seed as collab.py
NEG_PER_GAME = 4 # [HE] 4 unowned games per owned game

# read each table with pd.read_csv 
def loadData(folder):
    ids = {USER: str, GAME: str, "achievement": str} # ids read as strings to match the strings used in collab.py
    owned = pd.read_csv(f"{folder}/owned.csv", dtype=ids)
    unlocks = pd.read_csv(f"{folder}/unlocks.csv", dtype=ids)
    rarity = pd.read_csv(f"{folder}/rarity.csv", dtype=ids)
    games = pd.read_csv(f"{folder}/games.csv", dtype=ids)
    return owned, unlocks, rarity, games

def calcAttainmentRating(owned, unlocks, rarity, games):

    unlocks = unlocks.merge(rarity, how="left") # merge adds the rarity to each unlock
    unlocks["percent"] = unlocks["percent"].fillna(0) # achievements without rarity % count as 0% so all unlocks count equally

    unlocks["weight"] = 1 - unlocks["percent"] / 100 # [COOPER] 1 - p_a, with Steam's percentage turned into a decimal proportion
    # add up the weights of each player's unlocks in each game
    summed = unlocks.groupby([USER, GAME], as_index=False)["weight"].sum()

    # merge the sums and N_g onto every owned game
    ratings = owned.merge(summed, how="left")
    ratings = ratings.merge(games[[GAME, "num_achievements"]])
    ratings["weight"] = ratings["weight"].fillna(0) # owned games with nothing unlocked have attainment 0
    ratings["attainment"] = ratings["weight"] / ratings["num_achievements"] # divide by N_g, the number of achievements in the game
    
    return ratings[[USER, GAME, "attainment"]]

def calcEngagementScore(ratings):
    # [ZHANG] rank each player against the other owners of the same game, scored between 0-1
    percentile = ratings.groupby(GAME)["attainment"].rank(pct=True, method="average")
    ratings[TARGET] = MAX_SCORE * percentile # scale to the 0-5 rating range [FAST]
    return ratings[[USER, GAME, TARGET]]

# baseline: every owned game gets the top score, no achievement information
def calcOwnershipScores(owned):
    scores = owned[[USER, GAME]].copy()
    scores[TARGET] = float(MAX_SCORE)
    return scores

# [HE] 4 random games per owned game with each game equally likely to be picked
def findNegatives(owned, games):
    rng = np.random.default_rng(SEED) # fixed seed so results can be recreated

    negatives = pd.DataFrame({USER: owned[USER].repeat(NEG_PER_GAME).to_numpy(), GAME: rng.choice(games[GAME], size=len(owned) * NEG_PER_GAME)}) # 4 unowned games per owned game

    # pair each user with the games they own so we can remove them from the negatives
    ownedPairs = owned[USER] + "_" + owned[GAME]
    negativesPairs = negatives[USER] + "_" + negatives[GAME]
    negatives = negatives[~negativesPairs.isin(ownedPairs)] # flags any unowned games to be kept, dropping any that are owned by the same user

    return negatives.drop_duplicates() # drop duplicates in case the same negative was picked for the same user more than once

# unowned games added with score of 0
def addNegatives(scores, negatives):
    negatives = negatives.copy()
    negatives[TARGET] = 0.0
    return pd.concat([scores, negatives], ignore_index=True)

# python engagement.py <prepared folder>
if __name__ == "__main__":
    folder = sys.argv[1]
    owned, unlocks, rarity, games = loadData(folder)
    negatives = findNegatives(owned, games)

    ratings = calcAttainmentRating(owned, unlocks, rarity, games)  # A for every owned game
    engagement = addNegatives(calcEngagementScore(ratings), negatives)  # percentile x 5, plus negatives at 0    
    ownership = addNegatives(calcOwnershipScores(owned), negatives)

    engagement.to_csv(f"{folder}/engagement.csv", index=False)
    ownership.to_csv(f"{folder}/ownership.csv", index=False)
    print(f"owned rows: {len(owned):,}   negatives: {len(negatives):,}")
    print(engagement[TARGET].describe())