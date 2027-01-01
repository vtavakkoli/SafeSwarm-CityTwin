from concurrent.futures import ProcessPoolExecutor
from itertools import product

from src.v4.common import ROOT

from .controller import Settings as EnergySettings
from .run import episode


def Settings(margin, return_price=0.11, spread=0.35, novelty=0.62, **kwargs):
    return EnergySettings(margin, return_price, spread, novelty, **({"foresight": 0.0} | kwargs))


CANDIDATES = dict(
    info_d=None,
    e18=Settings(18, dock=False),
    e20=Settings(20),
    look=Settings(20, foresight=1.1),
    line=Settings(20, 0.04, 0.60, 0.45, foresight=1.8, priority=0.3),
    spread=Settings(20, 0.02, 0.65, 0.45),
    lean=Settings(20, 0.06, 0.30, 0.38, foresight=0.55),
    lean18=Settings(18, 0.06, 0.30, 0.38, dock=False, foresight=0.55),
)
CASES = list(product(["amsterdam", "vienna", "berlin", "prague", "london"], range(3), ["NE", "SW"], [4079]))


def dev(case):
    return [episode(ROOT / "results/v4", case, k, cfg) for k, cfg in CANDIDATES.items()]


if __name__ == "__main__":
    import pandas as pd

    with ProcessPoolExecutor(8) as pool:
        rows = []
        for group in pool.map(dev, CASES):
            rows.extend(group)
            df = pd.DataFrame(rows)
            df.to_csv(ROOT / "results/v4/development-info-e.csv", index=False)
    print(df.groupby("method").mean(numeric_only=True).T)
