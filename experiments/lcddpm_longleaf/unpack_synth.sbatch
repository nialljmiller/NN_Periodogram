#!/bin/bash
#SBATCH -J nnp-unpack -p general -c 2 --mem=8G -t 1:00:00 -o /hickory/users/n/i/nillmill/nnp/logs/%x_%j.out
set -e; cd /hickory/users/n/i/nillmill/lcddpm/synth; test ! -e lcddpm_v3g.npyd; mkdir lcddpm_v3g.npyd
/hickory/users/n/i/nillmill/lcddpm/venv/bin/python -c "import zipfile; zipfile.ZipFile(\"lcddpm_v3g.npz\").extractall(\"lcddpm_v3g.npyd\")"
touch lcddpm_v3g.npyd/done; ls -la lcddpm_v3g.npyd
