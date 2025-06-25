#!/bin/bash
### Install the package with a given type in a defined uv project with a define python version,
### and call it to check if it works
### example usage:
### ./pip_install.sh stable my_env 3.9
set -e -u

INSTALL_TYPE=$1 # stable, loose, etc..
ENV_NAME=${2:-alphanovo}
PYTHON_VERSION=${3:-3.11}

if [ "$INSTALL_TYPE" = "loose" ]; then
  INSTALL_STRING=""
else
  INSTALL_STRING="[${INSTALL_TYPE}]"
fi

# Initialize uv project if not exists
if [ ! -f "pyproject.toml" ]; then
  uv venv --python $PYTHON_VERSION
fi

uv sync --extra dev --extra tests --extra figures
# Add the package in editable mode
uv pip install -e "../.$INSTALL_STRING"
