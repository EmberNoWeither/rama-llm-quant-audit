---
type: paper
node_id: paper:chen2025_stockbench_can_llm
title: "StockBench: Can LLM Agents Trade Stocks Profitably In Real-world Markets?"
authors: ["Yanxu Chen", "Zijun Yao", "Yantao Liu", "Amy Xin", "Jin Ye", "Jianing Yu", "Lei Hou", "Juanzi Li"]
year: 2025
venue: "arXiv"
external_ids:
  arxiv: "2510.02209"
  doi: null
  s2: null
tags: ["llm-quant", "benchmark"]
added: 2026-12-19T04:57:48Z
---

# StockBench: Can LLM Agents Trade Stocks Profitably In Real-world Markets?

## One-line thesis
StockBench evaluates LLM trading agents in contamination-free environments and finds most fail to beat passive buy-and-hold.

## Problem / Gap
_TODO._

## Method
_TODO._

## Key Results
_TODO._

## Assumptions
_TODO._

## Limitations / Failure Modes
_TODO._

## Reusable Ingredients
_TODO._

## Open Questions
_TODO._

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
_TODO._

## Abstract (original)

> Large language models (LLMs) demonstrate strong potential as autonomous agents, with promising capabilities in reasoning, tool use, and sequential decision-making. While prior benchmarks have evaluated LLM agents in various domains, the financial domain remains underexplored, despite its significant economic value and complex reasoning requirements. Most existing financial benchmarks focus on static question-answering, failing to capture the dynamics of real-market trading. To address this gap, we introduce STOCKBENCH, a contamination-free benchmark designed to evaluate LLM agents in realistic, multi-month stock trading environments. Agents receive daily market signals -- including prices, fundamentals, and news -- and make sequential buy, sell, or hold decisions. Performance is measured using financial metrics such as cumulative return, maximum drawdown, and the Sortino ratio, capturing both profitability and risk management. We evaluate a wide range of state-of-the-art proprietary and open-source LLMs. Surprisingly, most models struggle to outperform the simple buy-and-hold baseline, while some models demonstrate the potential to achieve higher returns and stronger risk management. These findings highlight both the challenges and opportunities of LLM-based trading agents, showing that strong performance on static financial question-answering do not necessarily translate into effective trading behavior. We release STOCKBENCH as an open-source benchmark to enable future research on LLM-driven financial agents.

