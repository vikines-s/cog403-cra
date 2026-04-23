# CRA LLM Analysis

Code for COG403 project testing LLM performance on Compound Remote Associates problems.

## Setup

```
pip install pandas numpy scipy matplotlib boto3 statsmodels
```

## Data

- `data/bjb_norms.csv` - Bowden & Jung-Beeman (2003) norms for 144 CRA items
- `data/cra_chatgpt.csv` - browser-collected ChatGPT results (5 trials per item)
- `data/cra_claude.csv` - browser-collected Claude results (5 trials per item)
- `data/bedrock_results.csv` - output from run_bedrock.py (not included, generate by running the script)

## Running

To collect data from AWS Bedrock (requires credentials configured via `aws configure`):
```
python run_bedrock.py
```

To run analysis and generate figures (requires bedrock_results.csv in data/):
```
python analyze.py
```

Outputs: `stats.json` and `fig_*.png` files.
