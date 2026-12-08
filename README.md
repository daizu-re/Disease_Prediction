# Disease Prediction Using Bayesian Network

**Group 5 — Artificial Intelligence Project**

A small interactive Python project that demonstrates reasoning under uncertainty. A user selects symptoms and risk factors, and the application uses Bayes' rule to calculate posterior probabilities for four example conditions.

## Features

- Interactive web interface built with Streamlit
- Symptoms and risk-factor inputs
- Bayesian probability updating
- Posterior probability chart and ranked results
- Explanation of the inference steps
- Simple modular Python code

## Conditions included

- Dengue
- Malaria
- Influenza
- Typhoid

## Bayesian Network

The conceptual structure is:

```text
Risk Factors
     |
     v
 Disease Nodes
     |
     v
 Symptom Nodes
```

The program starts with illustrative prior probabilities. Risk factors adjust prior odds, and observed symptoms update the odds using likelihood ratios. The resulting scores are normalized to 100%.

For a selected symptom `S` and disease `D`, the likelihood ratio used in this teaching demo is:

`P(S | D) / P(S | background)`

The implementation assumes symptoms are conditionally independent given a disease. This is a simplified model intended to demonstrate Bayesian reasoning, not a clinically validated diagnostic model.

## Requirements

- Python 3.9 or newer
- pip

## Run locally

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (recommended):

   **Windows**
   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Project structure

```text
disease_prediction_bayesian_network/
├── app.py
├── bayes_network.py
├── requirements.txt
├── README.md
├── sample_cases.csv
├── .gitignore
└── tests/
    └── test_bayes_network.py
```

## Example test cases

The `sample_cases.csv` file contains example input combinations for demonstrating the model. They are synthetic examples, not real patient records.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## GitHub upload

```bash
git init
git add .
git commit -m "Add Bayesian network disease prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your own GitHub repository URL.

## Important disclaimer

This project is for academic demonstration only. The probabilities are hand-authored illustrative values and are not based on clinical datasets or validated medical research. It must not be used to diagnose, treat, or rule out any disease. A real medical decision requires professional evaluation and appropriate testing.
