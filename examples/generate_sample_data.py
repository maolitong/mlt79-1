import numpy as np
import pandas as pd


def generate_sample_dataset(n_rows: int = 1000, seed: int = 42, output_path: str = "examples/sample_data.csv"):
    np.random.seed(seed)

    age = np.random.normal(35, 10, n_rows).astype(int)
    age = np.clip(age, 18, 70)

    income = np.random.normal(50000, 15000, n_rows)
    income = np.clip(income, 15000, 150000).astype(int)

    gender = np.random.choice(["Male", "Female"], n_rows, p=[0.5, 0.5])

    education = np.random.choice(
        ["High School", "Bachelor", "Master", "PhD"],
        n_rows,
        p=[0.3, 0.4, 0.2, 0.1],
    )

    city = np.random.choice(
        ["Beijing", "Shanghai", "Guangzhou", "Shenzhen", "Hangzhou", "Chengdu", "Other"],
        n_rows,
        p=[0.25, 0.25, 0.15, 0.15, 0.1, 0.08, 0.02],
    )

    purchase_amount = income * np.random.uniform(0.05, 0.3, n_rows)

    churn = np.where(
        age > 50,
        np.random.choice([0, 1], n_rows, p=[0.7, 0.3]),
        np.random.choice([0, 1], n_rows, p=[0.85, 0.15]),
    )

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "gender": gender,
            "education_level": education,
            "city": city,
            "purchase_amount": np.round(purchase_amount, 2),
            "is_churned": churn,
        }
    )

    mask_missing = np.random.random(n_rows) < 0.05
    df.loc[mask_missing, "income"] = np.nan

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Sample data generated: {output_path} ({len(df)} rows, {len(df.columns)} columns)")
    return df


if __name__ == "__main__":
    generate_sample_dataset()
