import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)

REQUIRED_COLUMNS = [
    "customer_id",
    "age",
    "monthly_income",
    "monthly_expenses",
    "employment_years",
    "active_loans",
    "credit_inquiries",
    "loan_amount",
    "collateral_value",
    "monthly_installment",
    "late_payments",
    "avg_days_late"
]


def generate_synthetic_data():
    n = 500

    customers = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "age": np.random.randint(21, 70, n),
        "monthly_income": np.random.randint(2500, 25000, n),
        "monthly_expenses": np.random.randint(1200, 12000, n),
        "employment_years": np.round(np.random.uniform(0, 25, n), 1),
        "active_loans": np.random.randint(0, 6, n),
        "credit_inquiries": np.random.randint(0, 10, n)
    })

    customers["loan_amount"] = np.random.randint(5000, 300000, n)
    customers["collateral_value"] = customers["loan_amount"] * np.random.uniform(0.6, 2.0, n)
    customers["monthly_installment"] = np.round(
        customers["loan_amount"] / np.random.randint(24, 121, n),
        2
    )

    customers["late_payments"] = np.random.poisson(1.5, n)
    customers["avg_days_late"] = np.round(np.random.exponential(8, n), 1)

    print("Wygenerowano dane testowe.")
    return customers


def validate_data(customers):
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in customers.columns]

    if missing_columns:
        print("BŁĄD: Brakuje wymaganych kolumn:")
        for col in missing_columns:
            print("-", col)
        return False

    return True


def load_from_excel():
    file_name = input("Podaj nazwę pliku Excel, np. input_customers.xlsx: ")

    if not os.path.exists(file_name):
        print("Nie znaleziono pliku:", file_name)
        return None

    customers = pd.read_excel(file_name)

    if not validate_data(customers):
        return None

    print("Wczytano dane z Excela:", file_name)
    return customers


def load_from_csv():
    file_name = input("Podaj nazwę pliku CSV, np. input_customers.csv: ")

    if not os.path.exists(file_name):
        print("Nie znaleziono pliku:", file_name)
        return None

    customers = pd.read_csv(file_name)

    if not validate_data(customers):
        return None

    print("Wczytano dane z CSV:", file_name)
    return customers


def risk_category(score):
    if score < 30:
        return "Low Risk"
    elif score < 55:
        return "Medium Risk"
    elif score < 75:
        return "High Risk"
    else:
        return "Very High Risk"


def recommendation(row):
    if row["risk_category"] == "Low Risk":
        return "APPROVE"
    elif row["risk_category"] == "Medium Risk":
        return "MANUAL REVIEW"
    elif row["risk_category"] == "High Risk":
        return "REQUIRE ADDITIONAL COLLATERAL"
    else:
        return "REJECT"


def calculate_risk(customers):
    customers = customers.copy()

    customers["net_income"] = customers["monthly_income"] - customers["monthly_expenses"]

    customers["DTI"] = (
        (customers["monthly_expenses"] + customers["monthly_installment"])
        / customers["monthly_income"]
    )

    customers["LTV"] = customers["loan_amount"] / customers["collateral_value"]

    customers["payment_risk"] = (
        customers["late_payments"] * 6 +
        customers["avg_days_late"] * 1.5
    )

    customers["risk_score"] = (
        customers["DTI"] * 35 +
        customers["LTV"] * 25 +
        customers["late_payments"] * 5 +
        customers["avg_days_late"] * 1.2 +
        customers["credit_inquiries"] * 2 -
        customers["employment_years"] * 0.8
    )

    customers["risk_score"] = customers["risk_score"].clip(0, 100).round(2)
    customers["risk_category"] = customers["risk_score"].apply(risk_category)
    customers["default"] = np.where(customers["risk_score"] > 70, 1, 0)
    customers["decision"] = customers.apply(recommendation, axis=1)

    return customers


def stress_test(data, installment_increase):
    stressed = data.copy()

    stressed["stressed_monthly_installment"] = (
        stressed["monthly_installment"] * (1 + installment_increase)
    )

    stressed["stressed_DTI"] = (
        (stressed["monthly_expenses"] + stressed["stressed_monthly_installment"])
        / stressed["monthly_income"]
    )

    stressed["stressed_risk_score"] = (
        stressed["stressed_DTI"] * 35 +
        stressed["LTV"] * 25 +
        stressed["late_payments"] * 5 +
        stressed["avg_days_late"] * 1.2 +
        stressed["credit_inquiries"] * 2 -
        stressed["employment_years"] * 0.8
    )

    stressed["stressed_risk_score"] = stressed["stressed_risk_score"].clip(0, 100).round(2)
    stressed["stressed_risk_category"] = stressed["stressed_risk_score"].apply(risk_category)

    result = stressed["stressed_risk_category"].value_counts().reset_index()
    result.columns = ["risk_category", "customers_count"]
    result["installment_increase"] = str(int(installment_increase * 100)) + "%"

    return result


def scenario_analysis(customers):
    if not validate_data(customers):
        return

    base = calculate_risk(customers)

    print("\n===== SCENARIO ANALYSIS =====")

    income_drop = float(input("Spadek dochodu (%), np. 10: ")) / 100
    installment_increase = float(input("Wzrost rat (%), np. 20: ")) / 100

    scenario = customers.copy()

    scenario["monthly_income"] = scenario["monthly_income"] * (1 - income_drop)
    scenario["monthly_installment"] = scenario["monthly_installment"] * (1 + installment_increase)

    scenario = calculate_risk(scenario)

    base_summary = base["risk_category"].value_counts().reset_index()
    base_summary.columns = ["risk_category", "base_customers_count"]

    scenario_summary = scenario["risk_category"].value_counts().reset_index()
    scenario_summary.columns = ["risk_category", "scenario_customers_count"]

    result = pd.merge(
        base_summary,
        scenario_summary,
        on="risk_category",
        how="outer"
    ).fillna(0)

    result["change"] = (
        result["scenario_customers_count"] -
        result["base_customers_count"]
    )

    result["income_drop"] = str(int(income_drop * 100)) + "%"
    result["installment_increase"] = str(int(installment_increase * 100)) + "%"

    result.to_csv("scenario_analysis.csv", index=False)

    with pd.ExcelWriter("scenario_analysis.xlsx") as writer:
        result.to_excel(writer, sheet_name="Scenario Summary", index=False)
        scenario.to_excel(writer, sheet_name="Scenario Customers", index=False)

    print("\nSCENARIO RESULTS:")
    print(result)

    print("\nZapisano pliki:")
    print("- scenario_analysis.csv")
    print("- scenario_analysis.xlsx")


def run_analysis(customers):
    if not validate_data(customers):
        return

    customers = calculate_risk(customers)

    stress_10 = stress_test(customers, 0.10)
    stress_20 = stress_test(customers, 0.20)
    stress_30 = stress_test(customers, 0.30)

    stress_test_summary = pd.concat(
        [stress_10, stress_20, stress_30],
        ignore_index=True
    )

    features = customers[
        [
            "DTI",
            "LTV",
            "late_payments",
            "avg_days_late",
            "credit_inquiries",
            "employment_years",
            "active_loans"
        ]
    ]

    target = customers["default"]

    if target.nunique() < 2 or len(customers) < 10:
        accuracy = "Not enough data for reliable ML model"

        feature_importance = pd.DataFrame({
            "feature": features.columns,
            "importance": [0] * len(features.columns)
        })
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            random_state=42
        )

        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = str(round(accuracy_score(y_test, predictions) * 100, 2)) + "%"

        feature_importance = pd.DataFrame({
            "feature": features.columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False).round(4)

    summary = customers.groupby("risk_category").agg(
        customers_count=("customer_id", "count"),
        avg_income=("monthly_income", "mean"),
        avg_dti=("DTI", "mean"),
        avg_ltv=("LTV", "mean"),
        avg_risk_score=("risk_score", "mean")
    ).round(2)

    top_risky = customers.sort_values("risk_score", ascending=False).head(20)

    decision_summary = customers["decision"].value_counts().reset_index()
    decision_summary.columns = ["decision", "customers_count"]

    customers["risk_category"].value_counts().plot(kind="bar")
    plt.title("Credit Risk Distribution")
    plt.xlabel("Risk Category")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig("risk_distribution.png")
    plt.close()

    feature_importance.plot(
        x="feature",
        y="importance",
        kind="bar",
        legend=False
    )
    plt.title("Feature Importance - Random Forest")
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()

    customers.to_csv("credit_risk_customers.csv", index=False)
    summary.to_csv("credit_risk_summary.csv")
    top_risky.to_csv("top_20_risky_customers.csv", index=False)
    stress_test_summary.to_csv("stress_test_summary.csv", index=False)
    feature_importance.to_csv("feature_importance.csv", index=False)

    with pd.ExcelWriter("credit_risk_report.xlsx") as writer:
        customers.to_excel(writer, sheet_name="All Customers", index=False)
        summary.to_excel(writer, sheet_name="Summary")
        top_risky.to_excel(writer, sheet_name="Top Risky", index=False)
        decision_summary.to_excel(writer, sheet_name="Decision Summary", index=False)
        stress_test_summary.to_excel(writer, sheet_name="Stress Test", index=False)
        feature_importance.to_excel(writer, sheet_name="Feature Importance", index=False)

    print("\nGotowe.")
    print("Utworzono pliki:")
    print("- credit_risk_customers.csv")
    print("- credit_risk_summary.csv")
    print("- top_20_risky_customers.csv")
    print("- stress_test_summary.csv")
    print("- feature_importance.csv")
    print("- credit_risk_report.xlsx")
    print("- risk_distribution.png")
    print("- feature_importance.png")

    print("\nPodsumowanie ryzyka:")
    print(summary)

    print("\nPodsumowanie decyzji:")
    print(decision_summary)

    print("\nStress Test:")
    print(stress_test_summary)

    print("\nFeature Importance:")
    print(feature_importance)

    print("\nDokładność modelu Machine Learning:")
    print(accuracy)


def main():
    customers = None

    while True:
        print("\n===== CREDIT RISK ANALYSIS SYSTEM =====")
        print("1. Wygeneruj dane testowe")
        print("2. Wczytaj dane z Excela")
        print("3. Wczytaj dane z CSV")
        print("4. Uruchom analizę i wygeneruj raport")
        print("5. Scenario Analysis")
        print("6. Wyjście")

        choice = input("Wybierz opcję: ")

        if choice == "1":
            customers = generate_synthetic_data()

        elif choice == "2":
            customers = load_from_excel()

        elif choice == "3":
            customers = load_from_csv()

        elif choice == "4":
            if customers is None:
                print("Najpierw wybierz źródło danych: opcja 1, 2 albo 3.")
            else:
                run_analysis(customers)

        elif choice == "5":
            if customers is None:
                print("Najpierw załaduj dane: opcja 1, 2 albo 3.")
            else:
                scenario_analysis(customers)

        elif choice == "6":
            print("Zamykam program.")
            break

        else:
            print("Nieprawidłowa opcja. Wybierz 1-6.")


if __name__ == "__main__":
    main()
