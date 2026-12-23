#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
project_dir="$PWD"
paper_dir="$project_dir/../current_study"
venv_python="$project_dir/.build-venv/bin/python"
build_python="${HOME_ZARR_BUILD_PYTHON:-$venv_python}"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Build this Apple Silicon app on an arm64 Mac." >&2
    exit 1
fi

if [[ ! -x "$build_python" && "$build_python" == "$venv_python" ]]; then
    python3.12 -m venv "$project_dir/.build-venv"
    "$venv_python" -m pip install --only-binary=:all: -r requirements-build.txt
fi

"${build_python}" -c '
import platform
import sys

if sys.version_info[:2] != (3, 12) or platform.machine() != "arm64":
    raise SystemExit("Use a native arm64 Python 3.12 build environment.")
'

work_dir="$project_dir/.build-macos"
mkdir -p "$work_dir" "$project_dir/dist"
"$build_python" -m PyInstaller \
    --name "hOME-Zarr Converter" \
    --osx-bundle-identifier org.homezarr.converter \
    --target-architecture arm64 \
    --onedir --windowed --noconfirm --noupx \
    --distpath "$work_dir/dist" --workpath "$work_dir/work" --specpath "$work_dir" \
    --paths "$paper_dir" \
    --add-data "$paper_dir/selector_results.json:paper" \
    --add-data "$paper_dir/subset_manifest.json:paper" \
    --collect-submodules zarr.codecs \
    --collect-submodules numcodecs \
    --collect-submodules imagecodecs \
    --collect-binaries imagecodecs \
    --copy-metadata pyside6-essentials \
    --copy-metadata shiboken6 \
    --copy-metadata zarr \
    --copy-metadata numcodecs \
    --copy-metadata numpy \
    --copy-metadata scipy \
    --copy-metadata h5py \
    --copy-metadata tifffile \
    --copy-metadata imagecodecs \
    --copy-metadata spectral \
    --copy-metadata psutil \
    "$project_dir/run_converter.py"

bundle="$work_dir/dist/hOME-Zarr Converter.app"
codesign --verify --deep --strict "$bundle"
destination="$project_dir/dist/hOME-Zarr Converter.app"
if [[ -e "$destination" ]]; then
    backup="$(mktemp -d "$work_dir/previous-app.XXXXXX")"
    mv "$destination" "$backup/"
fi
mv "$bundle" "$destination"
codesign --verify --deep --strict "$destination"
printf 'Built %s\n' "$destination"
