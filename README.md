Data Visualization + ML Playground
==================================
Small Flask app to upload CSVs, preprocess, visualize and explore ML concepts.

Quick start (Windows)
---------------------
1. Install Python 3.9+ and Git.
2. Create a virtual env and install deps:
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

3. Run the app:
   python app.py
   Open http://127.0.0.1:5000/

Health / diagnostics
--------------------
Open http://127.0.0.1:5000/health to check templates, static assets and datasets.

Prepare to push to GitHub
-------------------------
1. Initialize git and create a repo locally:
   git init
   git add .
   git commit -m "Initial commit"

2a. Create a new GitHub repo and push (using gh CLI):
   gh repo create <your-username>/<repo-name> --public --source=. --remote=origin --push

2b. OR create repository on GitHub web UI, then:
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git branch -M main
   git push -u origin main

Notes
-----
- The dataset directory is ignored to avoid committing large files. Add sample CSVs separately if you want demos in the repo.
- For CI, a minimal GitHub Actions workflow is included in .github/workflows that checks Python syntax on push.
- If you prefer to auto-push using a Personal Access Token, use `gh` CLI or configure remote with token in the URL (avoid embedding tokens in code).
