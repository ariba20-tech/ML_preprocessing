from flask import Flask, render_template, request, send_file, redirect, url_for, flash, jsonify
import pandas as pd
import json
import os
import plotly.express as px
from datetime import datetime
import io
import numpy as np
from werkzeug.utils import secure_filename
import sys

app = Flask(__name__)
app.secret_key = "change-me"  # simple flask messages; replace for production

# add upload size limit (16 MB)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Use absolute paths so file lookups work regardless of current working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
METADATA_PATH = os.path.join(BASE_DIR, "metadata.json")

# ensure dataset directory exists
os.makedirs(DATASET_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".csv"}

def allowed_file(filename):
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS

def list_datasets():
    return [f for f in os.listdir(DATASET_DIR) if os.path.isfile(os.path.join(DATASET_DIR, f)) and allowed_file(f)]

def dataset_path(filename):
    # sanitize filename and return full path inside DATASET_DIR
    fname = os.path.basename(filename)
    return os.path.join(DATASET_DIR, fname)

def load_df_from_file(filename):
    path = dataset_path(filename)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)

def generate_metadata_for_file(path, df):
    metadata = {
        "dataset_name": os.path.basename(path),
        "file_size_kb": round(os.path.getsize(path) / 1024, 2),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    # store per-file metadata optionally; here we update top-level metadata.json
    try:
        with open(METADATA_PATH, "w") as f:
            json.dump(metadata, f, indent=4)
    except Exception:
        pass
    return metadata

@app.route("/")
def index():
    # show home with list of datasets
    datasets = list_datasets()
    featured = datasets[0] if datasets else None
    return render_template("index.html", datasets=datasets, featured=featured)

@app.route("/datasets")
def datasets():
    datasets = list_datasets()
    return render_template("datasets.html", datasets=datasets)

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("No file selected", "error")
            return redirect(request.url)
        # sanitize filename
        safe_name = secure_filename(file.filename)
        if not allowed_file(safe_name):
            flash("Only CSV files are allowed", "error")
            return redirect(request.url)
        # avoid overwrite: append timestamp if file exists
        dest = dataset_path(safe_name)
        if os.path.exists(dest):
            base, ext = os.path.splitext(safe_name)
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            safe_name = f"{base}_{timestamp}{ext}"
            dest = dataset_path(safe_name)
        try:
            file.save(dest)
        except Exception as e:
            flash(f"Failed to save file: {e}", "error")
            return redirect(request.url)
        flash(f"Uploaded {safe_name}", "success")
        return redirect(url_for("datasets"))
    return render_template("upload.html")

@app.route("/download")
def download():
    # supports ?file=filename
    filename = request.args.get("file")
    if filename:
        path = dataset_path(filename)
    else:
        # fallback to previous behavior if a single dataset exists
        files = list_datasets()
        path = dataset_path(files[0]) if files else None

    if path and os.path.exists(path):
        return send_file(path, as_attachment=True)
    return "Dataset not found", 404

@app.route("/preprocess", methods=["GET", "POST"])
def preprocess():
    datasets = list_datasets()
    filename = request.args.get("file") or (datasets[0] if datasets else None)
    if not filename:
        return render_template("preprocess.html", datasets=datasets, message="No datasets available", preview=None)

    try:
        df = load_df_from_file(filename)
    except Exception as e:
        return f"Error loading dataset: {e}", 500

    if request.method == "POST":
        # collect options
        keep_cols = request.form.getlist("keep_cols")
        drop_duplicates = request.form.get("drop_duplicates") == "on"
        drop_na = request.form.get("drop_na") == "on"
        remove_outliers = request.form.get("remove_outliers") == "on"
        outlier_factor = float(request.form.get("outlier_factor") or 1.5)
        encode_method = request.form.get("encode_method", "none")  # none|onehot|label
        fill_method = request.form.get("fill_method")  # none|mean|median|constant
        fill_constant = request.form.get("fill_constant")
        scale = request.form.get("scale")  # none|minmax|standard
        log_cols = request.form.getlist("log_cols")
        trim_rows = int(request.form.get("trim_rows") or 0)

        # apply column selection
        if keep_cols:
            df = df[keep_cols].copy()

        # drop duplicates
        if drop_duplicates:
            df = df.drop_duplicates()

        # trim rows
        if trim_rows and trim_rows > 0:
            df = df.head(trim_rows)

        # fill / drop missing
        if drop_na:
            df = df.dropna()
        else:
            if fill_method == "mean":
                for c in df.select_dtypes(include=["number"]).columns:
                    df[c].fillna(df[c].mean(), inplace=True)
            elif fill_method == "median":
                for c in df.select_dtypes(include=["number"]).columns:
                    df[c].fillna(df[c].median(), inplace=True)
            elif fill_method == "constant" and fill_constant != "":
                df = df.fillna(fill_constant)

        # remove outliers using IQR on numeric columns
        if remove_outliers:
            num_cols = df.select_dtypes(include=["number"]).columns
            for c in num_cols:
                q1 = df[c].quantile(0.25)
                q3 = df[c].quantile(0.75)
                iqr = q3 - q1
                low = q1 - outlier_factor * iqr
                high = q3 + outlier_factor * iqr
                df = df[(df[c] >= low) & (df[c] <= high)]

        # encoding non-numeric columns
        if encode_method == "onehot":
            cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            if cat_cols:
                df = pd.get_dummies(df, columns=cat_cols, dummy_na=False)
        elif encode_method == "label":
            cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
            for c in cat_cols:
                df[c] = pd.factorize(df[c])[0]

        # log transform selected columns
        for c in log_cols:
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                # use log1p to be safe with zeros/negatives (negatives will remain NaN)
                df[c] = np.log1p(df[c].clip(lower=0))

        # scaling
        numeric = df.select_dtypes(include=["number"]).columns.tolist()
        if scale == "minmax" and numeric:
            for c in numeric:
                col = df[c]
                minv, maxv = col.min(), col.max()
                if pd.isna(minv) or pd.isna(maxv) or minv == maxv:
                    continue
                df[c] = (col - minv) / (maxv - minv)
        elif scale == "standard" and numeric:
            for c in numeric:
                col = df[c]
                mean, std = col.mean(), col.std()
                if pd.isna(std) or std == 0:
                    continue
                df[c] = (col - mean) / std

        # save processed file
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        out_name = f"processed_{timestamp}_{os.path.basename(filename)}"
        out_path = dataset_path(out_name)
        df.to_csv(out_path, index=False)

        # update metadata for processed file
        generate_metadata_for_file(out_path, df)

        preview_html = df.head().to_html(classes="table", index=False)
        flash(f"Preprocessing complete. Saved as {out_name}", "success")
        return render_template("preprocess.html", datasets=datasets, selected=out_name, preview=preview_html, filename=out_name, columns=list(df.columns))

    # GET: show form with columns
    return render_template("preprocess.html", datasets=datasets, selected=filename, preview=df.head().to_html(classes="table", index=False), filename=filename, columns=list(df.columns))

@app.route("/visualize", methods=["GET"])
def visualize():
    datasets = list_datasets()
    filename = request.args.get("file") or (datasets[0] if datasets else None)
    if not filename:
        return render_template("visualize.html", datasets=datasets, chart=None, message="No datasets available")

    try:
        df = load_df_from_file(filename)
    except Exception as e:
        return f"Error loading dataset: {e}", 500

    cols = list(df.columns)
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    x = request.args.get("x") or (numeric_cols[0] if numeric_cols else cols[0])
    y = request.args.get("y") or None
    chart_type = request.args.get("type", "histogram")
    color = request.args.get("color") or None
    agg = request.args.get("agg", "mean")  # for bar charts
    limit = int(request.args.get("limit") or 0)

    # apply sampling/limit
    if limit and limit > 0:
        df = df.head(limit)

    try:
        if chart_type == "scatter" and y:
            fig = px.scatter(df, x=x, y=y, color=color, title=f"Scatter: {x} vs {y}")
        elif chart_type == "violin":
            fig = px.violin(df, y=x, color=color, box=True, points="all", title=f"Violin: {x}")
        elif chart_type == "line" and y:
            fig = px.line(df, x=x, y=y, color=color, title=f"Line: {x} vs {y}")
        elif chart_type == "bar":
            # groupby x and aggregate y (if provided) else count
            if y:
                grouped = df.groupby(x)[y].agg(agg).reset_index()
                fig = px.bar(grouped, x=x, y=y, color=color, title=f"Bar ({agg}): {x} by {y}")
            else:
                counts = df[x].value_counts().reset_index()
                counts.columns = [x, "count"]
                fig = px.bar(counts, x=x, y="count", title=f"Counts: {x}")
        elif chart_type == "box":
            fig = px.box(df, y=x, color=color, title=f"Box: {x}")
        elif chart_type == "density":
            # fallback to density heatmap for two numeric columns or density plot
            if y:
                fig = px.density_heatmap(df, x=x, y=y, title=f"Density: {x} vs {y}")
            else:
                fig = px.density_contour(df, x=x, title=f"Density: {x}")
        else:
            # histogram default
            fig = px.histogram(df, x=x, color=color, title=f"Histogram: {x}")
        chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')
    except Exception as e:
        chart_html = f"<p>Error generating chart: {e}</p>"

    return render_template("visualize.html", datasets=datasets, filename=filename, columns=cols, numeric_columns=numeric_cols, selected_x=x, selected_y=y, chart_type=chart_type, chart=chart_html, color_columns=cols)

@app.route("/metadata")
def metadata_view():
    datasets = list_datasets()
    filename = request.args.get("file") or (datasets[0] if datasets else None)
    if not filename:
        return render_template("metadata.html", datasets=datasets, info_text="No datasets available")

    try:
        df = load_df_from_file(filename)
    except Exception as e:
        return f"Error loading dataset: {e}", 500

    buf = io.StringIO()
    df.info(buf=buf)
    info_text = buf.getvalue()
    describe_html = df.describe(include="all").to_html(classes="table", na_rep="NaN")
    dtypes = df.dtypes.apply(lambda x: str(x)).to_dict()
    null_counts = df.isnull().sum().to_dict()

    # metadata file update
    generate_metadata_for_file(dataset_path(filename), df)

    return render_template("metadata.html", datasets=datasets, filename=filename, info_text=info_text, describe_html=describe_html, dtypes=dtypes, null_counts=null_counts)

# new: add /about route so templates using url_for('about') won't raise BuildError
@app.route("/about")
def about():
    datasets = list_datasets()
    metadata = {}
    data_path = None

    # try to read global metadata.json first
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f:
                metadata = json.load(f) or {}
        except Exception:
            metadata = {}

    # if no metadata and there is at least one dataset, generate metadata for the first dataset
    if (not metadata or "dataset_name" not in metadata) and datasets:
        first = datasets[0]
        try:
            df = load_df_from_file(first)
            data_path = dataset_path(first)
            metadata = generate_metadata_for_file(data_path, df)
        except Exception:
            metadata = {"error": "Unable to generate metadata for dataset."}
    # ensure metadata is a dict
    if not isinstance(metadata, dict):
        metadata = {"error": "Metadata unavailable"}

    return render_template("about.html", metadata=metadata, data_path=data_path, datasets=datasets)

@app.route("/ml")
def ml_modules():
    # simple landing page for ML visualizations (design doc: docs/visualization_modules.md)
    datasets = list_datasets()
    return render_template("ml_modules.html", datasets=datasets)

@app.route("/api/missing_heatmap")
def api_missing_heatmap():
    """
    Returns a small missing-value matrix for specified file.
    Query params:
      - file: dataset filename in dataset/
      - rows: maximum number of rows to include (default 200)
    Response JSON:
      { "columns": [...], "rows": [...], "matrix": [[0/1,...], ...] }
    """
    filename = request.args.get("file")
    rows = int(request.args.get("rows", 200))
    if not filename:
        return jsonify({"error": "file parameter required"}), 400
    try:
        df = load_df_from_file(filename)
    except FileNotFoundError:
        return jsonify({"error": "file not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    df_small = df.head(rows)
    # 1 indicates missing, 0 indicates present
    matrix = df_small.isnull().astype(int).values.tolist()
    cols = df_small.columns.tolist()
    row_labels = [str(i) for i in df_small.index.tolist()]

    return jsonify({"columns": cols, "rows": row_labels, "matrix": matrix})


@app.route("/api/scale_preview")
def api_scale_preview():
    """
    Return raw + scaled values for a numeric column.
    Query params:
      - file: dataset filename
      - column: column name
      - method: 'minmax' or 'standard'
      - sample: integer sample size limit (default 1000)
    Response JSON:
      { "column": col, "method": method, "raw": [...], "scaled": [...] }
    """
    filename = request.args.get("file")
    column = request.args.get("column")
    method = request.args.get("method", "minmax")
    sample = int(request.args.get("sample", 1000))

    if not filename or not column:
        return jsonify({"error": "file and column parameters required"}), 400

    try:
        df = load_df_from_file(filename)
    except FileNotFoundError:
        return jsonify({"error": "file not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if column not in df.columns:
        return jsonify({"error": f"column {column} not in dataset"}), 400

    # select numeric values only
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return jsonify({"error": "no numeric data in column"}), 400

    vals = series.values
    if len(vals) > sample:
        # sample uniformly for preview
        idx = np.linspace(0, len(vals) - 1, sample).astype(int)
        vals = vals[idx]

    vals_list = [float(x) for x in vals]

    if method == "minmax":
        minv = float(np.nanmin(vals))
        maxv = float(np.nanmax(vals))
        if maxv == minv:
            scaled = [0.0 for _ in vals_list]
        else:
            scaled = [float((x - minv) / (maxv - minv)) for x in vals_list]
    else:  # standard
        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        if std == 0 or np.isnan(std):
            scaled = [0.0 for _ in vals_list]
        else:
            scaled = [float((x - mean) / std) for x in vals_list]

    return jsonify({"column": column, "method": method, "raw": vals_list, "scaled": scaled})


@app.route("/api/encoding_preview")
def api_encoding_preview():
    """
    Return categorical encoding previews for a column.
    Query params:
      - file: dataset filename
      - column: categorical column name
      - top: integer top-k categories to return (default 20)
    Response JSON:
      {
        "column": column,
        "categories": [{"label": ..., "count": ...}, ...],
        "label_map": {"cat": id, ...}
      }
    """
    filename = request.args.get("file")
    column = request.args.get("column")
    top = int(request.args.get("top", 20))

    if not filename or not column:
        return jsonify({"error": "file and column parameters required"}), 400

    try:
        df = load_df_from_file(filename)
    except FileNotFoundError:
        return jsonify({"error": "file not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if column not in df.columns:
        return jsonify({"error": f"column {column} not in dataset"}), 400

    series = df[column].astype(str)
    counts = series.value_counts().head(top)
    categories = [{"label": k, "count": int(v)} for k, v in counts.items()]
    # label encoding map
    unique = series.dropna().unique().tolist()
    label_map = {str(val): idx for idx, val in enumerate(unique)}

    return jsonify({"column": column, "categories": categories, "label_map": label_map})

def verify_assets():
    """
    Check that expected templates and static assets exist and return a dict of results.
    This helps diagnose "nothing changed" or missing template issues.
    """
    expected_templates = [
        "index.html","upload.html","datasets.html","preprocess.html",
        "visualize.html","metadata.html","about.html","ml_modules.html"
    ]
    expected_static = [
        os.path.join("static","style.css"),
        os.path.join("static","script.js"),
        os.path.join("static","ml_style.css"),
        os.path.join("static","ml_script.js")
    ]
    results = {"templates": {}, "static": {}, "dataset_files": []}

    tmpl_dir = os.path.join(BASE_DIR, "templates")
    for t in expected_templates:
        path = os.path.join(tmpl_dir, t)
        ok = os.path.exists(path)
        results["templates"][t] = ok

    for s in expected_static:
        path = os.path.join(BASE_DIR, s)
        ok = os.path.exists(path)
        results["static"][s] = ok

    # list datasets
    results["dataset_files"] = list_datasets()

    return results

@app.route("/health")
def health():
    """
    Diagnostic page showing whether key templates/static files and datasets exist.
    Use this page to quickly confirm the frontend assets are present.
    """
    info = verify_assets()
    # simple HTML output so you can open in a browser instantly
    out = ["<h1>Health / Diagnostics</h1>"]
    out.append("<h2>Templates</h2><ul>")
    for t, ok in info["templates"].items():
        out.append(f"<li>{t}: {'OK' if ok else '<strong style=\"color:red\">MISSING</strong>'}</li>")
    out.append("</ul>")

    out.append("<h2>Static files</h2><ul>")
    for s, ok in info["static"].items():
        out.append(f"<li>{s}: {'OK' if ok else '<strong style=\"color:red\">MISSING</strong>'}</li>")
    out.append("</ul>")

    out.append("<h2>Datasets in dataset/</h2><ul>")
    if info["dataset_files"]:
        for f in info["dataset_files"]:
            out.append(f"<li>{f}</li>")
    else:
        out.append("<li><em>no dataset files found</em></li>")
    out.append("</ul>")

    out.append("<p>Check console where Flask is running for a printed summary as well.</p>")
    return "\n".join(out), 200

# Print a concise startup summary to console so you see missing files immediately.
if __name__ == "__main__":
    summary = verify_assets()
    missing_templates = [k for k,v in summary["templates"].items() if not v]
    missing_static = [k for k,v in summary["static"].items() if not v]
    if missing_templates or missing_static:
        print("=== Asset verification WARNING ===", file=sys.stderr)
        if missing_templates:
            print("Missing templates:", file=sys.stderr)
            for t in missing_templates:
                print("  -", t, file=sys.stderr)
        if missing_static:
            print("Missing static files:", file=sys.stderr)
            for s in missing_static:
                print("  -", s, file=sys.stderr)
        print("Open http://127.0.0.1:5000/health for diagnostics.", file=sys.stderr)
    else:
        print("All expected templates and static files found.", file=sys.stderr)

    app.run(debug=True)
