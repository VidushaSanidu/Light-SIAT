#!/usr/bin/env bash
set -e

# Resolve project root directory
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "Downloading datasets into ${ROOT_DIR}..."
wget -O datasets.zip 'https://www.dropbox.com/s/8n02xqv3l9q18r1/datasets.zip?dl=0'
unzip -q -o datasets.zip
rm -f datasets.zip
echo "✅ Datasets successfully downloaded and extracted to datasets/"
