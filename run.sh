#!/bin/bash

set -euo pipefail

# Always run from the project root.
cd "$(dirname "$0")"

echo "================================"
echo "AtlasAIAgent"
echo "================================"

# Require Python 3.11+.
python3 -c "import sys; assert sys.version_info >= (3, 11), 'Python 3.11+ is required'"

# Create virtual environment if needed.
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment.
source .venv/bin/activate

# Install runtime dependencies.
python -m pip install -r requirements.txt

# Verification mode.
if [ "${1:-}" = "verify" ]; then
    echo "Running project verification..."
    python verify_all.py
    exit $?
fi

# Start application.
echo "Starting Atlas API on port 8001..."
exec uvicorn atlas.app.main:app --host 0.0.0.0 --port 8001
