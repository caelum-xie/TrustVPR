"""Multinomial logistic regression with the EXP-26 penalty and a Gram preconditioner."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


def fit(x,y,weights,initial):
    # Weighted NLL + ||coefficients||^2 / (2*C), C=.02, no intercept penalty.
    n,d = x.shape
    design = np.ascontiguousarray(np.column_stack((np.ones(n),x)))
    penalty = np.full(d+1,50.)
    penalty[0] = 0
    gram = (design.T*(weights*.15))@design+np.diag(penalty)
    root = np.linalg.cholesky(gram)
    inverse = np.linalg.inv(root.T)
    start = np.zeros((d+1,3))
    start[:len(initial[0])] = np.array(initial).T
    row = np.arange(n)
    def obj(theta):
        beta = inverse@theta.reshape(-1,3)
        z = design@beta
        z -= z.max(axis=1,keepdims=True)
        target = z[row,y+1]
        np.exp(z,out=z)
        norm = z.sum(1)
        loss = weights@(np.log(norm)-target)+.5*(penalty[:,None]*beta**2).sum()
        z /= norm[:,None]
        z[row,y+1] -= 1
        grad = design.T@(weights[:,None]*z)+penalty[:,None]*beta
        return loss,(inverse.T@grad).ravel()
    res = minimize(obj,(root.T@start).ravel(),jac=True,method="L-BFGS-B",
                   options=dict(maxiter=180,ftol=1e-10,gtol=1e-5))
    assert res.success,res.message
    return (inverse@res.x.reshape(-1,3)).T.tolist()
