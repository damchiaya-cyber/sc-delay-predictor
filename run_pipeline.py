"""Run the whole workflow, start to finish:

    python run_pipeline.py

    1. generate_data  - build the SQLite database (weather snapshot + synthetic shipments)
    2. process_data   - join tables and build the model dataset
    3. explore_data   - exploratory figures
    4. train_model    - train, evaluate, save the model and metrics

Safe to re-run: every step overwrites its own output, nothing is appended.
(Optional and separate: `python -m src.extract_weather` refreshes the weather snapshot; needs internet.)
"""
import logging

from src import explore_data, generate_data, process_data, train_model

STEPS = [
    ("1/4 Generate data", generate_data.main),
    ("2/4 Process data", process_data.main),
    ("3/4 Explore data", explore_data.main),
    ("4/4 Train and evaluate model", train_model.main),
]

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    for name, step in STEPS:
        logging.info("=== %s ===", name)
        step()
    logging.info("Done. Launch the dashboard with: streamlit run app.py")
