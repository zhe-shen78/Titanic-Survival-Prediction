import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def extract_title(name: str) -> str:
    m = re.search(r",\s*([^\.]+)\.", name)
    t = m.group(1).strip() if m else ""
    repl = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Sir": "Rare",
        "Don": "Rare",
        "Dona": "Rare",
        "Jonkheer": "Rare",
        "Dr": "Rare",
        "Rev": "Rare",
        "Col": "Rare",
        "Major": "Rare",
        "Capt": "Rare",
    }
    t = repl.get(t, t)
    if t not in {"Mr", "Mrs", "Miss", "Master", "Rare"}:
        if t == "" and name:
            return "Rare"
        return "Rare"
    return t


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    df["Sex"] = df["Sex"].map({"male": 1, "female": 0}).astype(int)
    df["Embarked"] = df["Embarked"].fillna("S")
    age_group = df.groupby(["Title", "Pclass"])['Age'].transform(lambda s: s.fillna(s.median()))
    df["Age"] = age_group.fillna(df["Age"].median())
    fare_group = df.groupby(["Pclass"])['Fare'].transform(lambda s: s.fillna(s.median()))
    df["Fare"] = fare_group.fillna(df["Fare"].median())
    df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["TicketGroupSize"] = df.groupby("Ticket")["Ticket"].transform("count").astype(int)
    df = pd.get_dummies(df, columns=["Embarked", "Title"], drop_first=False)
    return df


def build_matrices(train_df: pd.DataFrame, test_df: pd.DataFrame):
    y = train_df["Survived"].astype(int)
    train_df = train_df.drop(columns=["Survived"])
    cols_drop = ["Name", "Ticket", "Cabin"]
    train_df = train_df.drop(columns=[c for c in cols_drop if c in train_df.columns])
    test_df = test_df.drop(columns=[c for c in cols_drop if c in test_df.columns])
    X_train, X_test = train_df.align(test_df, join="left", axis=1, fill_value=0)
    return X_train, X_test, y


def train_and_predict(X_train: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame):
    model = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y, cv=cv, scoring="accuracy")
    print(f"CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    model.fit(X_train, y)
    preds = model.predict(X_test)
    return preds


def ensure_parent(path: Path):
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def run_pipeline(train_path: Path, test_path: Path, out_path: Path):
    train_raw = load_csv(train_path)
    test_raw = load_csv(test_path)
    combined = pd.concat([train_raw.drop(columns=["Survived"]), test_raw], ignore_index=True)
    combined_fe = feature_engineering(combined)
    train_fe = combined_fe.iloc[: len(train_raw)].copy()
    train_fe["Survived"] = train_raw["Survived"].values
    test_fe = combined_fe.iloc[len(train_raw) :].copy()
    X_train, X_test, y = build_matrices(train_fe, test_fe)
    preds = train_and_predict(X_train, y, X_test)
    ensure_parent(out_path)
    pd.DataFrame({"PassengerId": test_raw["PassengerId"], "Survived": preds.astype(int)}).to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


def make_synthetic(n: int = 300, random_state: int = 42):
    rng = np.random.RandomState(random_state)
    sexes = rng.choice(["male", "female"], size=n)
    pclass = rng.choice([1, 2, 3], size=n, p=[0.2, 0.3, 0.5])
    embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.7, 0.2, 0.1])
    age = rng.normal(30, 14, size=n)
    age[rng.rand(n) < 0.15] = np.nan
    fare = rng.normal(30, 20, size=n)
    fare[rng.rand(n) < 0.05] = np.nan
    sibsp = rng.poisson(0.5, size=n)
    parch = rng.poisson(0.4, size=n)
    has_cabin = rng.rand(n) < 0.15
    cabins = np.array(["C123", "B45", "E12", "D5"])
    cabin = np.where(has_cabin, rng.choice(cabins, size=n), np.nan)
    titles_map = {"male": ["Mr", "Master", "Dr", "Rev"], "female": ["Mrs", "Miss", "Ms", "Mme", "Lady"]}
    titles = np.array([rng.choice(titles_map[s]) for s in sexes])
    names = np.array([f"Surname{rng.randint(0, 1000)}, {t}. First{rng.randint(0, 1000)}" for t in titles])
    ticket = np.array([f"{rng.randint(10000, 99999)}" for _ in range(n)])
    pid = np.arange(1, n + 1)
    base = 0.5 + 0.25 * (sexes == "female") - 0.12 * (pclass - 1) - 0.01 * np.nan_to_num(age) / 50 + 0.02 * np.nan_to_num(fare) / 50 + 0.05 * (parch + sibsp >= 3)
    survived = (rng.rand(n) < base).astype(int)
    df = pd.DataFrame({
        "PassengerId": pid,
        "Survived": survived,
        "Pclass": pclass,
        "Name": names,
        "Sex": sexes,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Ticket": ticket,
        "Fare": fare,
        "Cabin": cabin,
        "Embarked": embarked,
    })
    split = int(n * 0.8)
    train_df = df.iloc[:split].copy()
    test_df = df.iloc[split:].drop(columns=["Survived"]).copy()
    return train_df, test_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default=str(Path("data") / "train.csv"))
    parser.add_argument("--test", type=str, default=str(Path("data") / "test.csv"))
    parser.add_argument("--out", type=str, default=str(Path("submissions") / "titanic_submission.csv"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out_path = Path(args.out)
    if args.check:
        train_df, test_df = make_synthetic()
        combined = pd.concat([train_df.drop(columns=["Survived"]), test_df], ignore_index=True)
        combined_fe = feature_engineering(combined)
        train_fe = combined_fe.iloc[: len(train_df)].copy()
        train_fe["Survived"] = train_df["Survived"].values
        test_fe = combined_fe.iloc[len(train_df) :].copy()
        X_train, X_test, y = build_matrices(train_fe, test_fe)
        preds = train_and_predict(X_train, y, X_test)
        ensure_parent(out_path)
        pd.DataFrame({"PassengerId": test_df["PassengerId"], "Survived": preds.astype(int)}).to_csv(out_path, index=False)
        print(f"Saved: {out_path}")
        return
    train_path = Path(args.train)
    test_path = Path(args.test)
    if not train_path.exists() or not test_path.exists():
        print("缺少数据文件。请将Kaggle Titanic的train.csv与test.csv放在data目录或指定路径。")
        sys.exit(2)
    run_pipeline(train_path, test_path, out_path)


if __name__ == "__main__":
    main()

