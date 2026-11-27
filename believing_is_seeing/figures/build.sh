#!/usr/bin/env bash
# Rebuild the figures that are drawn from data in this repository. Needs the Inter font.
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-out}
mkdir -p "$out"

FIGMODE=cues python3 fig_cues_path.py data/figdata_main.json data/paper_tables.tex data/paper_tables.tex "$out/fig_cues" data/figdata_extra.json
FIGMODE=path python3 fig_cues_path.py data/figdata_main.json data/paper_tables.tex data/paper_tables.tex "$out/fig_path" data/figdata_extra.json
python3 fig_sizedose.py data/figdata_main.json "$out/fig_size_dose" data/figdata_extra.json
python3 fig_subspace.py data/sub_data.json data/sub_tables.json "$out/fig_subspace_removal"
python3 fig_objrest_llava.py "$out/fig_objrest_llava"
python3 fig_supp_levers.py "$out/fig_supp_levers"
python3 fig_supp_sufficiency.py "$out/fig_supp_sufficiency"
