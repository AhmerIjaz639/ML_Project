#!/usr/bin/env bash
# Creates the empty folder structure (Linux / macOS / Git Bash)
mkdir -p ML_Project_GroupXX/{data,notebooks,src,outputs/{logs,figures,results},paper,report/figures_used_in_report}
touch ML_Project_GroupXX/{README.md,requirements.txt,config.yaml}
touch ML_Project_GroupXX/{data,outputs,paper,report,src,notebooks}/README.md
echo "Done: ML_Project_GroupXX created"
