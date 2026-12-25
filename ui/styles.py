"""Scoped linguistic studio styling for Elevvo NLP Internship."""
from __future__ import annotations

NLP_CSS = """
<style>
  .nlp-top {
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-left: 4px solid #4338CA;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
  }
  .nlp-top p { margin: 2px 0 0 0; font-size: 0.9rem; opacity: 0.9; }
  .kw-chip {
    display: inline-block;
    padding: 3px 9px;
    margin: 2px 4px 2px 0;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
  }
  .kw-match { background: #DCFCE7; color: #166534; }
  .kw-miss { background: #FEF3C7; color: #92400E; }
  div[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-top: 3px solid #4338CA;
    border-radius: 8px;
    padding: 10px 12px;
  }
</style>
"""
