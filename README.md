# Prode Mundial 2026

Probabilistic + game-theory engine for FIFA World Cup 2026 pools.

## Description

This project implements a sophisticated prediction and optimization system for World Cup 2026 predictions. It combines:

- **Statistical Modeling**: Dixon-Coles probabilistic model for match outcomes
- **Game Theory**: Pool optimization strategies for competitive predictions
- **Simulation Engine**: Monte Carlo tournament simulation
- **Data Integration**: Web scraping and match result tracking

## Features

- Probabilistic match outcome prediction
- Tournament simulation with multiple strategies
- Group stage and knockout stage simulation
- Third-place match handling
- Player model management
- Pick generation and validation
- Sanity reporting and auditing

## Project Structure

```
.
├── src/                          # Source code
│   ├── models/                   # Probabilistic models (Dixon-Coles, etc.)
│   ├── simulation/               # Tournament simulation logic
│   ├── strategy/                 # Game theory strategies
│   ├── validation/               # Validation utilities
│   └── utils/                    # Helper functions
├── scripts/                      # Pipeline scripts
│   ├── 01_scrape_data.py        # Fetch match data
│   ├── 02_fit_model.py          # Train statistical model
│   ├── 03_simulate_tournament.py # Run simulations
│   ├── 04_generate_picks.py     # Generate predictions
│   └── ...
├── tests/                        # Test suite
├── config/                       # Configuration files
├── data/                         # Input data (ignored)
├── output/                       # Generated outputs (ignored)
└── pyproject.toml               # Project metadata
```

## Installation

```bash
pip install -r requirements.txt
# or
pip install .
```

### Requirements

- Python >=3.10
- numpy, pandas, scipy
- matplotlib, tabulate
- requests, beautifulsoup4
- tqdm, joblib

## Usage

Run the pipeline scripts in order:

```bash
python scripts/01_scrape_data.py       # Collect match history
python scripts/02_fit_model.py         # Train Dixon-Coles model
python scripts/03_simulate_tournament.py  # Simulate tournament
python scripts/04_generate_picks.py    # Generate optimal picks
python scripts/05_sanity_report.py     # Validation report
```

## Testing

```bash
pytest
```

## License

MIT
