"""Generate a realistic synthetic student dataset (data/student_data.csv).

Replace the output with your real dataset if you have one - the analysis
only requires the columns listed in the README.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 2500
AS_OF = pd.Timestamp("2025-06-30")

COURSES = {  # name: (price, popularity weight)
    "Data Science Bootcamp": (45000, 0.20),
    "Python for Beginners": (8000, 0.22),
    "SQL & Databases": (10000, 0.17),
    "Power BI Mastery": (12000, 0.13),
    "Machine Learning A-Z": (30000, 0.11),
    "Web Development": (25000, 0.10),
    "Digital Marketing": (15000, 0.07),
}
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
          "Pune", "Kolkata", "Ahmedabad", "Lucknow", "Jaipur"]


def generate(seed: int = SEED, n: int = N) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(COURSES)
    course = rng.choice(names, n, p=[COURSES[c][1] for c in names])
    price = np.array([COURSES[c][0] for c in course], dtype=float)

    enroll = pd.Timestamp("2024-07-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    max_days = (AS_OF - enroll).days.to_numpy()

    # latent engagement drives sessions, progress, completion and recency
    eng = rng.beta(2, 2.5, n)
    sessions = np.clip(rng.poisson(4 + eng * 36), 0, 60)
    progress = np.clip(eng * 100 + rng.normal(0, 12, n), 0, 100).round(1)
    completed = ((progress > 68) & (rng.random(n) < 0.8)).astype(int)
    progress = np.where(completed == 1, 100.0, progress)

    active_span = np.clip((eng * max_days * rng.uniform(0.6, 1.3, n)).astype(int), 0, max_days)
    recent = rng.random(n) < (0.15 + 0.45 * eng)  # engaged students tend to still be active
    last = np.where(recent, max_days - rng.integers(0, 25, n).clip(0, max_days), active_span)
    last_activity = enroll + pd.to_timedelta(np.clip(last, 0, max_days), unit="D")

    discount = rng.choice([1.0, 0.9, 0.8, 0.7], n, p=[0.55, 0.2, 0.15, 0.1])
    df = pd.DataFrame({
        "student_id": [f"STU{100000 + i}" for i in range(n)],
        "city": rng.choice(CITIES, n),
        "course_name": course,
        "enrollment_date": enroll.strftime("%Y-%m-%d"),
        "last_activity_date": last_activity.strftime("%Y-%m-%d"),
        "completed": completed,
        "amount_paid": (price * discount).round(0),
        "sessions_attended": sessions,
        "course_progress": progress,
    })

    # repeat enrollments (same student, another course)
    repeats = df.sample(int(n * 0.08), random_state=seed).copy()
    repeats["course_name"] = rng.choice(names, len(repeats))
    df = pd.concat([df, repeats], ignore_index=True)

    # inject realistic dirt: duplicates, missing values, mixed date formats
    df = pd.concat([df, df.sample(40, random_state=seed)], ignore_index=True)
    df.loc[df.sample(60, random_state=1).index, "city"] = np.nan
    df.loc[df.sample(50, random_state=2).index, "sessions_attended"] = np.nan
    df.loc[df.sample(45, random_state=3).index, "course_progress"] = np.nan
    idx = df.sample(80, random_state=4).index
    df.loc[idx, "enrollment_date"] = pd.to_datetime(df.loc[idx, "enrollment_date"]).dt.strftime("%d/%m/%Y")
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "student_data.csv"
    out.parent.mkdir(exist_ok=True)
    generate().to_csv(out, index=False)
    print(f"Saved {out}")
