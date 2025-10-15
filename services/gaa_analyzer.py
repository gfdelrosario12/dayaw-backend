import pandas as pd

def clean_amount(df):
    """Clean and convert the AMT column to numeric."""
    df["AMT"] = (
        df["AMT"]
        .replace({",": ""}, regex=True)
        .fillna(0)
        .astype(float)
    )
    return df


def analyze_overview(df: pd.DataFrame):
    """Generate top-level summary statistics."""
    df = clean_amount(df)
    total_budget = df["AMT"].sum()
    agency_count = df["AGENCY"].nunique()
    dept_count = df["DEPARTMENT"].nunique()

    disbursement_rate = 72.5  # Placeholder (can be computed from actual disbursed data later)

    return {
        "total_budget": total_budget,
        "agency_count": agency_count,
        "department_count": dept_count,
        "disbursementRate": disbursement_rate,
    }


def analyze_by_sector(df: pd.DataFrame):
    """Sum of budget per Department / Sector."""
    df = clean_amount(df)
    grouped = df.groupby("UACS_DPT_DSC")["AMT"].sum().reset_index()
    grouped.rename(columns={"UACS_DPT_DSC": "name", "AMT": "value"}, inplace=True)
    return grouped.to_dict(orient="records")


def analyze_by_agency(df: pd.DataFrame):
    """Sum of budget per Agency."""
    df = clean_amount(df)
    grouped = df.groupby("UACS_AGY_DSC")["AMT"].sum().reset_index()
    grouped.rename(columns={"UACS_AGY_DSC": "name", "AMT": "budget"}, inplace=True)
    grouped["disbursed"] = grouped["budget"] * 0.75  # Simulated utilization
    return grouped.to_dict(orient="records")


def analyze_by_expense(df: pd.DataFrame):
    """Sum of budget per Expense Category."""
    df = clean_amount(df)
    grouped = df.groupby("UACS_EXP_DSC")["AMT"].sum().reset_index()
    grouped.rename(columns={"UACS_EXP_DSC": "name", "AMT": "value"}, inplace=True)
    return grouped.to_dict(orient="records")


def analyze_by_region(df: pd.DataFrame):
    """Sum of budget by Regional Office (UACS_OPER_DSC)."""
    df = clean_amount(df)

    region_column = "UACS_OPER_DSC" if "UACS_OPER_DSC" in df.columns else None
    if not region_column:
        return []

    grouped = df.groupby(region_column)["AMT"].sum().reset_index()
    grouped.rename(columns={region_column: "region", "AMT": "value"}, inplace=True)
    grouped = grouped[grouped["region"].notnull() & (grouped["region"] != "")]
    grouped.sort_values(by="value", ascending=False, inplace=True)

    return grouped.to_dict(orient="records")

def analyze_by_fund(df: pd.DataFrame):
    """Returns budget totals grouped by fund subcategory"""
    if df.empty or "UACS_FUNDSUBCAT_DSC" not in df.columns:
        return []

    grouped = df.groupby("UACS_FUNDSUBCAT_DSC")["AMT"].sum().reset_index()
    grouped = grouped.sort_values("AMT", ascending=False)
    return [{"name": row["UACS_FUNDSUBCAT_DSC"], "value": float(row["AMT"])} for _, row in grouped.iterrows()]