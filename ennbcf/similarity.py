"""Step 2: the similarity measures PCC, ACos, ITR and IPWR.

Each function is written in the item-item form of the article, Sim^Item(i, j),
and takes R with shape users x items. Passing R.T (items x users) gives the
user-user form Sim^User(u, v): the roles of users and items swap, so mu_Item
then holds the user means mu^User, and so on.

A similarity that is undefined (no co-ratings or zero variance) is set to 0.
"""
import numpy as np


def divide(a, b):
    """a / b, with 0 where b is 0."""
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def statistics(R):
    """rated[u', i] = 1 if r_u',i != •, the item means mu^Item and population
    standard deviations sigma^Item over U_i, and the user means mu^User over I_u."""
    rated = (R > 0).astype(float)
    mu_Item = divide(R.sum(axis=0), rated.sum(axis=0))
    mu_User = divide(R.sum(axis=1), rated.sum(axis=1))
    sigma_Item = np.sqrt(divide((((R - mu_Item) * rated) ** 2).sum(axis=0), rated.sum(axis=0)))
    return rated, mu_Item, mu_User, sigma_Item


def corated_correlation(d, rated):
    """sum d_i d_j / (sqrt(sum d_i^2) sqrt(sum d_j^2)), every sum over u' in U_i ∩ U_j.
    d[u', i] is the adjusted rating, 0 where r_u',i = •."""
    numerator = d.T @ d
    sq = (d ** 2).T @ rated          # sq[i, j] = sum over u' in U_i ∩ U_j of d_u',i^2
    return divide(numerator, np.sqrt(sq * sq.T))


def Sim_PCC(R):
    """Eqs. (3)-(4): ratings adjusted by the mean of the compared item, r_u',i - mu_i^Item."""
    rated, mu_Item, _, _ = statistics(R)
    return corated_correlation((R - mu_Item) * rated, rated)


def Sim_ACos(R):
    """Eqs. (5)-(6): ratings adjusted by the mean of the rating user, r_u',i - mu_u'^User."""
    rated, _, mu_User, _ = statistics(R)
    return corated_correlation((R - mu_User[:, None]) * rated, rated)


def Sim_ITR(R):
    """Eqs. (7)-(9): ITR = Triangle' x URP."""
    rated, mu_Item, _, sigma_Item = statistics(R)

    # Eq. (7), over U_i ∪ U_j with • = 0:
    # |r_i - r_j|^2 = |r_i|^2 + |r_j|^2 - 2 r_i . r_j
    dot = R.T @ R
    length_sq = np.diag(dot).copy()
    distance = np.sqrt(np.maximum(length_sq[:, None] + length_sq[None, :] - 2 * dot, 0))
    length_sum = np.sqrt(length_sq)[:, None] + np.sqrt(length_sq)[None, :]
    Sim_Triangle = 1 - np.divide(distance, length_sum, out=np.ones_like(distance), where=length_sum > 0)

    # Eq. (8)
    x = np.abs(mu_Item[:, None] - mu_Item) * np.abs(sigma_Item[:, None] - sigma_Item)
    Sim_URP = 1 - 1 / (1 + np.exp(-x))

    return Sim_Triangle * Sim_URP                                    # Eq. (9)


def Sim_IPWR(R, beta=0.5, gamma=0.5):
    """Eqs. (10)-(12): IPWR = beta * RPB + gamma * IPCC."""
    rated, mu_Item, mu_User, sigma_Item = statistics(R)

    # Eq. (10): each rating becomes r_u',i * mu_i^Item - r_u',i * mu_u'^User.
    # The numerator runs over U_i ∩ U_j, each denominator term over all of U_i (or U_j).
    d = (R * mu_Item - R * mu_User[:, None]) * rated
    norm = np.sqrt((d ** 2).sum(axis=0))
    Sim_IPCC = divide(d.T @ d, norm[:, None] * norm)

    # Eq. (11)
    x = np.abs(mu_Item[:, None] - mu_Item) * np.abs(sigma_Item[:, None] - sigma_Item)
    Sim_RPB = np.cos(x)

    return beta * Sim_RPB + gamma * Sim_IPCC                         # Eq. (12)


MEASURES = {"PCC": Sim_PCC, "ACos": Sim_ACos, "ITR": Sim_ITR, "IPWR": Sim_IPWR}
