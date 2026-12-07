"""EN-NBCF: neighborhood naive Bayes collaborative filtering with an
expected-value prediction rule.

Variable names follow the notation of the article (Method details):
  R                      rating matrix, users x items, 0 = unrated (•)
  Y                      rating classes {1, 2, 3, 4, 5}
  alpha                  Laplace smoothing parameter
  I_u, U_i               items rated by user u, users who rated item i
  T_u_Item, T_u_User     selected neighbors T_u^Item(i) and T_u^User(i)
  K_Item, K_User         neighborhood sizes K^Item and K^User
  P_UB, P_IB, P_Hybrid   posteriors, Eqs. (17)-(19)
  P_tilde                normalized posterior, Eq. (20)
  r_hat_M, r_hat_E       predictions, Eqs. (21)-(22)

All probabilities are stored as logarithms (prefix log_), because a product
of many probabilities can become 0 in floating point.
In the code, class y is stored at index y - 1. K = None means K = all, which
gives the original NBCF.
"""
import numpy as np

Y = np.array([1, 2, 3, 4, 5])


class ENNBCF:

    def __init__(self, n_users, n_items, alpha=0.01):
        self.n_users = n_users
        self.n_items = n_items
        self.alpha = alpha

    def fit(self, users, items, ratings):
        """Steps 1 and 4: priors and likelihood tables from the training ratings."""
        alpha = self.alpha

        self.R = np.zeros((self.n_users, self.n_items), dtype=int)
        self.R[users, items] = ratings

        # is_y[y - 1][u, i] = 1 if r_u,i = y
        is_y = [(self.R == y).astype(np.float32) for y in Y]

        # Step 1, Eq. (1): P^Item(r_i = y), stored as log_P_Item_prior[i, y - 1]
        count = np.stack([m.sum(axis=0) for m in is_y], axis=1)      # #{u' : r_u',i = y}
        rated = count.sum(axis=1, keepdims=True)                     # #{u' : r_u',i != •}
        self.log_P_Item_prior = np.log((count + alpha) / (rated + len(Y) * alpha))

        # Step 1, Eq. (2): P^User(r_u = y), stored as log_P_User_prior[u, y - 1]
        count = np.stack([m.sum(axis=1) for m in is_y], axis=1)      # #{i' : r_u,i' = y}
        rated = count.sum(axis=1, keepdims=True)                     # #{i' : r_u,i' != •}
        self.log_P_User_prior = np.log((count + alpha) / (rated + len(Y) * alpha))

        # Step 4, Eq. (15): P^Item(r_j = k | r_i = y), stored as log_P_Item_lik[i, y - 1, j, k - 1].
        # count[y, k, i, j] = #{u' : r_u',j = k and r_u',i = y}
        count = np.stack([np.stack([is_y[y].T @ is_y[k] for k in range(len(Y))])
                          for y in range(len(Y))])
        rated = count.sum(axis=1, keepdims=True)                     # #{u' : r_u',j != • and r_u',i = y}
        log_P = np.log((count + alpha) / (rated + len(Y) * alpha))
        self.log_P_Item_lik = np.ascontiguousarray(log_P.transpose(2, 0, 3, 1), dtype=np.float32)
        del count, rated, log_P

        # Step 4, Eq. (16): P^User(r_v = k | r_u = y), stored as log_P_User_lik[u, y - 1, v, k - 1].
        # count[y, k, u, v] = #{i' : r_v,i' = k and r_u,i' = y}
        count = np.stack([np.stack([is_y[y] @ is_y[k].T for k in range(len(Y))])
                          for y in range(len(Y))])
        rated = count.sum(axis=1, keepdims=True)                     # #{i' : r_v,i' != • and r_u,i' = y}
        log_P = np.log((count + alpha) / (rated + len(Y) * alpha))
        self.log_P_User_lik = np.ascontiguousarray(log_P.transpose(2, 0, 3, 1), dtype=np.float32)
        del count, rated, log_P
        return self

    def P_UB(self, u, i, Sim_Item, K_Item_list):
        """Steps 3 and 5 for UB: Eqs. (13) and (17), for every K^Item in K_Item_list.

        Returns log P_UB(r_u,i = y), shape (len(K_Item_list), |Y|), and |T_u^Item(i)| for each K.
        """
        I_u = np.flatnonzero(self.R[u])
        # Eq. (13): the items of I_u sorted from most to least similar to i
        T_u_Item = I_u[np.argsort(-Sim_Item[i, I_u], kind="stable")]
        # log P^Item(r_j = r_u,j | r_i = y) for every j, shape (|Y|, |I_u|)
        log_lik = self.log_P_Item_lik[i][:, T_u_Item, self.R[u, T_u_Item] - 1]
        return self._posterior(self.log_P_Item_prior[i], log_lik, K_Item_list)

    def P_IB(self, u, i, Sim_User, K_User_list):
        """Steps 3 and 5 for IB: Eqs. (14) and (18), for every K^User in K_User_list."""
        U_i = np.flatnonzero(self.R[:, i])
        # Eq. (14): the users of U_i sorted from most to least similar to u
        T_u_User = U_i[np.argsort(-Sim_User[u, U_i], kind="stable")]
        # log P^User(r_v = r_v,i | r_u = y) for every v, shape (|Y|, |U_i|)
        log_lik = self.log_P_User_lik[u][:, T_u_User, self.R[T_u_User, i] - 1]
        return self._posterior(self.log_P_User_prior[u], log_lik, K_User_list)

    @staticmethod
    def _posterior(log_prior, log_lik, K_list):
        """log prior + sum of the log likelihoods of the first K neighbors, for every K.
        If fewer than K candidates exist, all are used: |T| = min(K, number of candidates)."""
        n = log_lik.shape[1]
        running_sum = np.zeros((len(Y), n + 1))
        running_sum[:, 1:] = np.cumsum(log_lik, axis=1, dtype=np.float64)
        size_T = np.array([n if K is None else min(K, n) for K in K_list])
        log_P = log_prior + running_sum[:, size_T].T
        return log_P, size_T


def P_Hybrid(log_P_IB, size_T_User, log_P_UB, size_T_Item):
    """Eq. (19) in log space: the exponents 1 / (1 + |T|) become divisions."""
    return log_P_IB / (1 + size_T_User[..., None]) + log_P_UB / (1 + size_T_Item[..., None])


def P_tilde(log_P):
    """Eq. (20): normalized posterior (log-sum-exp: subtract the maximum before exp)."""
    P = np.exp(log_P - log_P.max(axis=-1, keepdims=True))
    return P / P.sum(axis=-1, keepdims=True)


def r_hat_M(P_tilde):
    """Eq. (21): maximum posterior. argmax returns the first maximum, so ties go to the lowest rating."""
    return Y[P_tilde.argmax(axis=-1)]


def r_hat_E(P_tilde):
    """Eq. (22): expected value, sum over y of y * P_tilde(r_u,i = y)."""
    return P_tilde @ Y
