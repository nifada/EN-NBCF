"""MAE and RMSE of every configuration on a set of ratings."""
import numpy as np

from .model import ENNBCF, P_Hybrid, P_tilde, r_hat_M, r_hat_E
from .similarity import MEASURES

RULES = ("M", "E")


def evaluate(train, test, n_users, n_items, K_list, measures=tuple(MEASURES), alpha=0.01):
    """Fit EN-NBCF on `train` and predict every rating in `test` (both are (users, items, ratings)).

    Returns MAE and RMSE (Eqs. 23-24) for every measure, K and rule:
      UB[s, K^Item, rule, metric]
      IB[s, K^User, rule, metric]
      Hybrid[s, K^User, K^Item, rule, metric]
    with rule 0 = M, 1 = E and metric 0 = MAE, 1 = RMSE.
    """
    model = ENNBCF(n_users, n_items, alpha).fit(*train)
    R = model.R.astype(float)
    n_K, n_s = len(K_list), len(measures)
    abs_err = {"UB": np.zeros((n_s, n_K, 2)), "IB": np.zeros((n_s, n_K, 2)),
               "Hybrid": np.zeros((n_s, n_K, n_K, 2))}
    sq_err = {v: np.zeros_like(e) for v, e in abs_err.items()}

    for s, name in enumerate(measures):
        # Step 2 (stored as float32 to save memory)
        Sim_Item = MEASURES[name](R).astype(np.float32)
        Sim_User = MEASURES[name](R.T).astype(np.float32)

        for u, i, r in zip(*test):
            log_P_UB, size_T_Item = model.P_UB(u, i, Sim_Item, K_list)    # (K^Item, |Y|)
            log_P_IB, size_T_User = model.P_IB(u, i, Sim_User, K_list)    # (K^User, |Y|)
            # all (K^User, K^Item) pairs at once, shape (K^User, K^Item, |Y|)
            log_P_Hybrid = P_Hybrid(log_P_IB[:, None], size_T_User[:, None],
                                    log_P_UB[None], size_T_Item[None])

            for variant, log_P in (("UB", log_P_UB), ("IB", log_P_IB), ("Hybrid", log_P_Hybrid)):
                P = P_tilde(log_P)
                for rule, r_hat in enumerate((r_hat_M(P), r_hat_E(P))):
                    abs_err[variant][s, ..., rule] += np.abs(r - r_hat)
                    sq_err[variant][s, ..., rule] += (r - r_hat) ** 2

    E = len(test[2])                      # |E|, the number of evaluated ratings
    return {v: np.stack([abs_err[v] / E, np.sqrt(sq_err[v] / E)], axis=-1) for v in abs_err}
