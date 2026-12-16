"""The base pipeline on the 9,108 papers: the '?' states, the decision in both orders, the teacher-forced log-prob of
the true authors, the tool decision, and whether the model names the authors; one branch per model, as the reported
runs (full_run.py, mistral_run.py, llama_run.py). Every experiment uses the folder it writes as its --run_dir."""
