"""Applio / HSVC Voice-to-Voice Conversion Benchmark Suite.

Modeled after lars76/pitch-benchmark with:
  - Standardized multi-corpus & clean/degraded acoustic conditions (corpora.py)
  - Objective phonetic, pitch, dynamics, independent speaker-SV, and acoustic-cleanliness metrics (metrics.py)
  - Bootstrap 95% CIs + Holm-Bonferroni pairwise significance testing (stats.py)
  - Pluggable model runner registry for HSVC, RVC v2, One-Shot, and custom VC models (runners.py)
  - Resumable evaluation (run.py), speed/latency benchmarking (speed.py), and Markdown report generation (report.py)
"""
