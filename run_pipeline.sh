#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python src/download.py
python src/clean.py
python src/analysis.py
echo "Done. Launch the app with: streamlit run app/streamlit_app.py"
