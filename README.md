# Agentic SIEM

Autonomous cyber-threat hunting on UNSW-NB15 with three agents
(filter, RNN, decision tree), PostgreSQL logging, a network
simulation and a Streamlit demo.

## Setup
    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Data
Put UNSW-NB15_1.csv and NUSW-NB15_features.csv in data/raw/
(not pushed to Git).

## Tests
    pytest
