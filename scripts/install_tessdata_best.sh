#!/usr/bin/env bash
# Download the more accurate tessdata_best models (nep + eng) into ./tessdata
# and point the project at them. No sudo needed.
#   bash scripts/install_tessdata_best.sh
# Then make sure .env has: TESSDATA_DIR=tessdata
# (System-wide alternative: sudo cp tessdata/nep.traineddata /usr/share/tesseract-ocr/5/tessdata/)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tessdata
for lang in nep eng osd; do
  if [ ! -s "tessdata/$lang.traineddata" ]; then
    echo "downloading $lang.traineddata (tessdata_best)"
    curl -fL --retry 3 -o "tessdata/$lang.traineddata" \
      "https://github.com/tesseract-ocr/tessdata_best/raw/main/$lang.traineddata"
  fi
done
ls -lh tessdata
grep -q '^TESSDATA_DIR=' .env 2>/dev/null || echo 'TESSDATA_DIR=tessdata' >> .env
tesseract --tessdata-dir tessdata --list-langs
