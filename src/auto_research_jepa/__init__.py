"""
Autoresearch on a JEPA.

    benchmark/   the fixed part: data, preprocessing, time budget, scoring
    research/    the loop that asks an agent for a change to train.py and keeps or drops it
    cloud/       training on a Modal GPU with a spending limit
    reporting/   leaderboard, results page and MLflow

The part the agent changes is not in this package: it is experiment/train.py.
"""
