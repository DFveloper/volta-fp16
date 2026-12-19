#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 loops.py
python3 deps.py >deps.csv
python3 schedule.py >schedule.csv
python3 report.py
python3 tables.py
