# Multi-Task Learning with Gradient Surgery

This project demonstrates a compact TensorFlow multi-task learning system with a shared backbone, two task-specific heads, and a custom PCGrad training loop to reduce gradient conflict.

## What is included

- A deterministic synthetic dataset with two related binary classification tasks.
- A baseline trainer that naively sums task losses.
- A PCGrad trainer that computes task gradients separately, logs cosine similarity, and applies gradient surgery to the shared backbone.
- A Streamlit dashboard for gradient conflict monitoring, metric comparison, and shared representation inspection.
- Docker and Docker Compose support for reproducible startup.

## How to run locally

1. Install dependencies from `requirements.txt`.
2. Generate the model summary:

   `python generate_model_summary.py`

3. Train the baseline and PCGrad models:

   `python train_baseline.py`

   `python train_pcgrad.py`

4. Start the dashboard:

   `streamlit run streamlit_app.py`

## Docker

Start the app with:

`docker-compose up --build`

## Notes

- The dataset is synthetic so the repository is fully self-contained.
- The tasks are intentionally partially conflicting to make PCGrad behavior visible.
- Results are written to the `results/` directory.
