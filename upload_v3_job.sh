#!/bin/bash
#SBATCH -J abc3_upload
#SBATCH -p cyclopes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH -o /scratch/ralbe/ipole_abc_web/upload_v3_%j.out
cd /scratch/ralbe/ipole_abc_web
HF_HOME=/home/ralbe/.cache/huggingface .venv311/bin/python -u commit_rest.py "$@"   # HF_HOME: the login token lives there, not in the shell's HF_HOME
