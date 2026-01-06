Overview
- Purpose: interactive, educational visualizations for preprocessing, regression, classification, clustering, evaluation and dimensionality reduction.
- Aimed at beginners: clean UI, step-by-step controls, instant feedback.

General tech recommendations
- Frontend: Plotly.js for interactive charts (hover, zoom, built-in export), D3.js for custom animations (centroid movement, decision tree expansion). Use lightweight UI (vanilla JS or small framework like Alpine.js / React if preferred).
- Backend: Flask or FastAPI serving endpoints that run scikit-learn pipelines; return JSON/Plotly HTML fragments. Use joblib to persist models if needed.
- Data flow: upload CSV → backend endpoint loads/persists Pandas DataFrame → preprocessing endpoints transform and optionally save processed CSV → visualization endpoints accept parameters and return chart HTML or JSON.

Modules

1) Data Preprocessing Visualizer
- What it shows: missing data patterns, scaling effects, categorical encoding result.
- Charts & interactions:
  - Missing values heatmap (Plotly heatmap) with toggles for column/row clustering and thresholding.
  - Before vs After scaling: side-by-side histograms/density plots for selected numeric columns with slider to animate transition between raw/minmax/standard.
  - Categorical encoding visualization: original category bar chart vs one-hot matrix heatmap; label encoding mapping table.
- Animations: tween histograms when switching scalers (Plotly frames or simple CSS/JS crossfade).
- Interactions: select columns, preview percentiles, restore original.
- Backend: endpoints to compute missing matrix, scaled versions, encoders (scikit-learn: StandardScaler, MinMaxScaler, OneHotEncoder).

2) Regression Models Visualization
- What it shows: model fit on data, adjustable parameters, live predictions.
- Charts & interactions:
  - Linear regression: scatter plot + fitted line; sliders to adjust slope & intercept updating predictions in real-time (client-side for toy or server-side for real model).
  - Polynomial regression: scatter + smooth fitted polynomial curve; degree selector and regularization slider.
  - Real-time updates: input controls (x value) update predicted y immediately.
- Animations: smooth curve updates, residual lines that highlight points with large errors.
- Backend: scikit-learn LinearRegression, PolynomialFeatures + LinearRegression; optional endpoint for prediction.

3) Classification Models Visualization
- What it shows: decision boundaries, KNN neighborhoods, decision tree splits.
- Charts & interactions:
  - Logistic Regression: 2D scatter with colored decision boundary (Plotly contour), regularization slider.
  - KNN: scatter with nearest-neighbor linking when hovering a point; adjustable K via slider; show prediction on selected point.
  - Decision Tree: visualize splits node-by-node (D3 tree diagram) and highlight data subset for each node; slider to grow/prune depth.
- Animations: animate tree expansion, animate K change by highlighting different neighbors smoothly.
- Backend: scikit-learn LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier. Backend can compute boundary grid for contour plots.

4) Clustering Visualization
- What it shows: cluster assignment over iterations, centroids movement.
- Charts & interactions:
  - K-Means with adjustable K: scatter plot colored by cluster, centroids as markers; animation of centroid movement per iteration (D3 or Plotly frames).
  - Before vs After clustering: show raw data vs colored cluster view side-by-side.
- Interactions: play/pause iteration animation, set init method, random seed.
- Backend: scikit-learn KMeans with return of per-iteration centroids (use kmeans.partial_fit loop to collect states).

5) Model Evaluation Dashboard
- What it shows: confusion matrix, ROC curve, metrics meters.
- Charts & interactions:
  - Confusion matrix as a heatmap with clickable cells to filter data points.
  - ROC interactive plot with threshold slider; show TPR/FPR values updating.
  - Metric dials/meter bars for Accuracy, Precision, Recall, F1 (animated).
- Backend: compute metrics with scikit-learn metrics and return JSON for frontend charts.

6) Dimensionality Reduction
- What it shows: PCA 2D/3D embeddings and feature importance.
- Charts & interactions:
  - 2D/3D Plotly scatter of PCA components with point color by label/cluster; slider to choose n_components.
  - Feature importance: bar chart showing feature loadings for selected principal component.
- Backend: scikit-learn PCA to compute components and explained variance.

Integration patterns
- Use API endpoints that return:
  - JSON data arrays (x,y,color) for Plotly frontends OR
  - full Plotly HTML snippets (fig.to_html) for direct injection.
- For animations, consider returning frames or server-side precomputed steps.
- Keep endpoints small and single-responsibility: /api/preprocess, /api/visualize/regression, /api/visualize/classifier, /api/model/eval.

UX guidelines
- Clean card-based layout, left control panel, right visualization area.
- Use white background with strong yellow accents for CTAs and highlights.
- Provide presets / example datasets for instant demos.
- Show "before/after" toggles and an "undo" for preprocessing steps.
- Keep interactions fast: do client-side simulation for small demos (adjust slope locally) and server calls for heavier work.

Security & performance
- Sanitize dataset names, enforce upload limits, run heavy training in background tasks if needed, cache results.

# (Add full, detailed module descriptions as discussed: Data Preprocessing Visualizer, Regression, Classification, Clustering, Model Evaluation, Dimensionality Reduction)
# Each module includes: visual explanation, charts/animations/interactions, recommended frontend libs (Plotly/D3), recommended backend (Flask/FastAPI + scikit-learn), example endpoints and data requirements.
