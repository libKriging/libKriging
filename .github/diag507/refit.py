"""#507 diagnostic: the data of sklearn's check_fit_idempotent, MLPKrigingRegressor
refitted N times in one process. Prints, per fit, the log-likelihood, theta and a
hash of the predictions, then the number of distinct outcomes."""
import hashlib
import sys
import time

import numpy as np
from sklearn.model_selection import ShuffleSplit

from pylibkriging.sklearn import MLPKrigingRegressor

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = np.random.RandomState(0)
X = rng.normal(loc=100, size=(100, 2))
y = rng.normal(size=100)
train, test = next(ShuffleSplit(test_size=0.2, random_state=rng).split(X))

outcomes = {}
for i in range(N):
    t = time.time()
    reg = MLPKrigingRegressor().fit(X[train], y[train])
    p = reg.predict(X[test])
    h = hashlib.md5(p.tobytes()).hexdigest()[:12]
    ll = reg.model_.logLikelihood()
    theta = np.asarray(reg.model_.theta()).ravel()
    outcomes.setdefault(h, []).append(i)
    print(f"fit {i:2d}: pred {h} ll {ll!r} theta {np.array2string(theta, precision=17)} "
          f"p[:3] {np.array2string(p[:3], precision=6)} ({time.time() - t:.1f}s)", flush=True)

print(f"RESULT: {len(outcomes)} distinct outcome(s) over {N} fits: "
      + ", ".join(f"{h} x{len(v)}" for h, v in outcomes.items()))
sys.exit(0)
