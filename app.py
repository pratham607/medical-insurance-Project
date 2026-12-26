
# ============================================================
# 1. IMPORTS AND CONFIGURATION
# ============================================================

import os
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash
)

from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = os.environ.get(
    "INSURA_SECRET_KEY",
    "insura-local-development-key"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "insurance_bundle.joblib"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

CATEGORICAL_COLUMNS = ["sex", "smoker", "region"]
ALLOWED_EXTENSIONS = {"csv"}


# ============================================================
# 2. MODEL LOADING
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "insurance_bundle.joblib was not found."
        )

    return joblib.load(MODEL_PATH)


# ============================================================
# 3. INSURANCE PREDICTION
# ============================================================

def predict_insurance(customer_data, bundle):

    customer = pd.DataFrame([customer_data])

    encoder = bundle["encoder"]
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    encoded_data = encoder.transform(
        customer[CATEGORICAL_COLUMNS]
    )

    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoder.get_feature_names_out(),
        index=customer.index
    )

    customer = pd.concat(
        [
            customer.drop(columns=CATEGORICAL_COLUMNS),
            encoded_df
        ],
        axis=1
    )

    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(customer)

    prediction = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    if not np.isfinite(prediction):
        raise ValueError("The model returned an invalid prediction.")

    return prediction


# ============================================================
# 4. INSURANCE PREDICTOR ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    profile = None
    error = None

    model_ready = MODEL_PATH.exists()

    if request.method == "POST":

        try:

            customer_data = {
                "age": int(request.form["age"]),
                "sex": request.form["sex"],
                "bmi": float(request.form["bmi"]),
                "children": int(request.form["children"]),
                "smoker": request.form["smoker"],
                "region": request.form["region"]
            }

            if not 18 <= customer_data["age"] <= 100:
                raise ValueError("Age must be between 18 and 100.")

            if not 10 <= customer_data["bmi"] <= 60:
                raise ValueError("BMI must be between 10 and 60.")

            if not 0 <= customer_data["children"] <= 10:
                raise ValueError("Children must be between 0 and 10.")

            if customer_data["sex"] not in ["male", "female"]:
                raise ValueError("Invalid sex selection.")

            if customer_data["smoker"] not in ["yes", "no"]:
                raise ValueError("Invalid smoking status.")

            if customer_data["region"] not in [
                "northeast", "northwest",
                "southeast", "southwest"
            ]:
                raise ValueError("Invalid region selection.")

            bundle = load_model()

            prediction = predict_insurance(
                customer_data,
                bundle
            )

            profile = customer_data

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        page="predictor",
        prediction=prediction,
        profile=profile,
        error=error,
        model_ready=model_ready
    )


# ============================================================
# 5. CSV FILE HELPERS
# ============================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_uploaded_dataframe():

    filename = session.get("uploaded_csv")

    if not filename:
        return None

    file_path = UPLOAD_FOLDER / filename

    if not file_path.exists():
        session.pop("uploaded_csv", None)
        session.pop("uploaded_csv_original", None)
        return None

    try:
        return pd.read_csv(file_path)

    except Exception:
        return None


# ============================================================
# 6. DATASET INFORMATION
# ============================================================

def get_column_information(df):

    column_info = []

    for column in df.columns:

        if pd.api.types.is_numeric_dtype(df[column]):
            column_type = "Number"

        elif pd.api.types.is_datetime64_any_dtype(df[column]):
            column_type = "Date"

        else:
            column_type = "Text"

        sample_values = (
            df[column]
            .dropna()
            .astype(str)
            .head(3)
            .tolist()
        )

        column_info.append({
            "name": column,
            "kind": column_type,
            "sample": ", ".join(sample_values) or "—",
            "missing": int(df[column].isna().sum())
        })

    return column_info


def get_dataset_summary(df):

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }


# ============================================================
# 7. CSV VISUALISATION FUNCTION
# ============================================================

def generate_chart(df, chart_type, x_col, y_col, color_col):

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if x_col not in df.columns:
        raise ValueError("Please select a valid X-axis column.")

    if y_col and y_col not in df.columns:
        raise ValueError("Please select a valid Y-axis column.")

    if color_col and color_col not in df.columns:
        raise ValueError("Please select a valid grouping column.")

    color = color_col or None

    if chart_type == "histogram":

        if not pd.api.types.is_numeric_dtype(df[x_col]):
            raise ValueError("Histogram requires a numerical X-axis.")

        chart = px.histogram(
            df, x=x_col, color=color,
            marginal="box",
            title=f"Distribution of {x_col}",
            template="plotly_white"
        )

    elif chart_type == "bar":

        if y_col:
            chart = px.bar(
                df, x=x_col, y=y_col, color=color,
                title=f"{y_col} by {x_col}",
                template="plotly_white"
            )
        else:
            counts = df[x_col].value_counts().reset_index()
            counts.columns = [x_col, "Count"]

            chart = px.bar(
                counts, x=x_col, y="Count",
                title=f"Count of {x_col}",
                template="plotly_white"
            )

    elif chart_type == "scatter":

        if not y_col:
            raise ValueError("Select a Y-axis column.")

        chart = px.scatter(
            df, x=x_col, y=y_col, color=color,
            title=f"{y_col} vs {x_col}",
            template="plotly_white"
        )

    elif chart_type == "box":

        chart = px.box(
            df,
            x=x_col if y_col else None,
            y=y_col or x_col,
            color=color,
            title=f"Box Plot of {y_col or x_col}",
            template="plotly_white"
        )

    elif chart_type == "violin":

        chart = px.violin(
            df,
            x=x_col if y_col else None,
            y=y_col or x_col,
            color=color,
            box=True,
            points="outliers",
            title=f"Violin Plot of {y_col or x_col}",
            template="plotly_white"
        )

    elif chart_type == "pie":

        counts = df[x_col].value_counts().reset_index()
        counts.columns = [x_col, "Count"]

        chart = px.pie(
            counts,
            names=x_col,
            values="Count",
            title=f"Distribution of {x_col}",
            template="plotly_white",
            hole=0.35
        )

    elif chart_type == "line":

        if not y_col:
            raise ValueError("Select a Y-axis column.")

        chart = px.line(
            df, x=x_col, y=y_col, color=color,
            markers=True,
            title=f"{y_col} over {x_col}",
            template="plotly_white"
        )

    elif chart_type == "area":

        if not y_col:
            raise ValueError("Select a Y-axis column.")

        chart = px.area(
            df, x=x_col, y=y_col, color=color,
            title=f"{y_col} across {x_col}",
            template="plotly_white"
        )

    elif chart_type == "density":

        if x_col not in numeric_columns:
            raise ValueError(
                "Density plots require a numerical X-axis."
            )

        chart = px.histogram(
            df, x=x_col, color=color,
            histnorm="probability density",
            marginal="rug",
            title=f"Density Distribution of {x_col}",
            template="plotly_white"
        )

    elif chart_type == "count":

        counts = df[x_col].value_counts().reset_index()
        counts.columns = [x_col, "Count"]

        chart = px.bar(
            counts,
            x=x_col,
            y="Count",
            title=f"Category Count: {x_col}",
            template="plotly_white"
        )

    elif chart_type == "heatmap":

        if len(numeric_columns) < 2:
            raise ValueError(
                "At least two numerical columns are required."
            )

        correlation = df[numeric_columns].corr()

        chart = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="Blues",
            title="Feature Correlation Heatmap",
            template="plotly_white"
        )

    else:
        raise ValueError("Unsupported chart type.")

    chart.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_family="DM Sans",
        margin=dict(l=25, r=25, t=60, b=30),
        height=430
    )

    return chart.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={
            "responsive": True,
            "displayModeBar": True
        }
    )


# ============================================================
# 8. DATA EXPLORER ROUTE
# ============================================================

@app.route("/explorer", methods=["GET", "POST"])
def explorer():

    # Handle CSV upload

    if request.method == "POST" and "csv_file" in request.files:

        file = request.files["csv_file"]

        if not file or file.filename == "":
            flash("Please select a CSV file.", "error")
            return redirect(url_for("explorer"))

        if not allowed_file(file.filename):
            flash("Only CSV files are supported.", "error")
            return redirect(url_for("explorer"))

        try:

            test_df = pd.read_csv(file)

            if test_df.empty:
                raise ValueError("The CSV contains no data rows.")

            if len(test_df.columns) == 0:
                raise ValueError("The CSV contains no columns.")

            file.stream.seek(0)

            original_filename = secure_filename(file.filename)
            unique_filename = f"{uuid4().hex}_{original_filename}"

            file_path = UPLOAD_FOLDER / unique_filename
            file.save(file_path)

            # Remove the previous upload for this session

            old_filename = session.get("uploaded_csv")

            if old_filename and old_filename != unique_filename:
                old_path = UPLOAD_FOLDER / old_filename

                if old_path.exists():
                    old_path.unlink()

            session["uploaded_csv"] = unique_filename
            session["uploaded_csv_original"] = original_filename

            flash("Dataset uploaded successfully.", "success")

        except Exception as e:
            flash(f"Unable to read CSV: {e}", "error")

        return redirect(url_for("explorer"))


    # Load the uploaded dataset

    df = get_uploaded_dataframe()
    df_ready = df is not None

    summary = None
    column_info = []
    preview_html = None
    numeric_summary_html = None

    columns = []
    numeric_columns = []
    categorical_columns = []

    chart_html = None
    chart_error = None

    uploaded_filename = session.get(
        "uploaded_csv_original", ""
    )

    uploaded_size = 0

    if df_ready:

        uploaded_file = UPLOAD_FOLDER / session["uploaded_csv"]

        if uploaded_file.exists():
            uploaded_size = uploaded_file.stat().st_size

        # Dataset overview

        summary = get_dataset_summary(df)

        column_info = get_column_information(df)

        columns = df.columns.tolist()

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = [
            col for col in columns
            if col not in numeric_columns
        ]

        # Data preview

        preview_html = df.head(8).to_html(
            classes="data-table",
            index=False,
            border=0,
            na_rep="—"
        )

        # Numerical statistics

        if numeric_columns:

            numeric_summary_html = (
                df[numeric_columns]
                .describe()
                .round(2)
                .to_html(
                    classes="data-table",
                    border=0
                )
            )

        # Chart configuration

        chart_type = request.args.get(
            "chart_type", "histogram"
        )

        x_col = request.args.get(
            "x_col",
            numeric_columns[0] if numeric_columns else columns[0]
        )

        y_col = request.args.get("y_col", "")
        color_col = request.args.get("color_col", "")

        if x_col not in columns:
            x_col = columns[0]

        if y_col not in columns:
            y_col = ""

        if color_col not in columns:
            color_col = ""

        # Generate chart

        if request.args.get("build_chart") == "1":

            try:

                chart_html = generate_chart(
                    df,
                    chart_type,
                    x_col,
                    y_col,
                    color_col
                )

            except Exception as e:
                chart_error = str(e)

    else:

        chart_type = "histogram"
        x_col = ""
        y_col = ""
        color_col = ""


    return render_template(
        "index.html",
        page="explorer",
        df_ready=df_ready,
        summary=summary,
        column_info=column_info,
        preview_html=preview_html,
        numeric_summary_html=numeric_summary_html,
        columns=columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        chart_html=chart_html,
        chart_error=chart_error,
        selected_chart=chart_type,
        x_col=x_col,
        y_col=y_col,
        color_col=color_col,
        uploaded_filename=uploaded_filename,
        uploaded_size=uploaded_size,
        model_ready=MODEL_PATH.exists()
    )


# ============================================================
# 9. REMOVE UPLOADED DATASET
# ============================================================

@app.route("/explorer/clear", methods=["POST"])
def clear_upload():

    filename = session.pop("uploaded_csv", None)
    session.pop("uploaded_csv_original", None)

    if filename:

        file_path = UPLOAD_FOLDER / filename

        if file_path.exists():
            file_path.unlink()

    flash("Dataset removed successfully.", "success")

    return redirect(url_for("explorer"))


# ============================================================
# 10. ERROR HANDLING
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "File is too large. Please upload a CSV under 10 MB.",
        "error"
    )

    return redirect(url_for("explorer"))


# ============================================================
# 11. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(debug=True)
