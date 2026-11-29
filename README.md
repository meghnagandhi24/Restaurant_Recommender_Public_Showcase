# Multimodal RAG-Based Restaurant & Recipe Recommender

An AI engineering project exploring structured data extraction, semantic search, hybrid retrieval, and image-based retrieval across restaurant and recipe datasets.

## Overview

This project is being developed incrementally toward a multimodal Retrieval-Augmented Generation (RAG) recommendation system.

Milestone 1 establishes separate data-ingestion and retrieval foundations:

- LLM-based structured restaurant data extraction.
- Recipe data ingestion and image association.
- Keyword-based and semantic recipe text retrieval.
- Hybrid text ranking using Reciprocal Rank Fusion (RRF).
- CLIP-based recipe image embeddings and image-to-image retrieval.
- Initial retrieval evaluation.

**Scope:** Restaurant ingestion and recipe retrieval are independent workflows. Recipe text and image retrieval are also separate. Multimodal fusion, unified recommendations, and LLM-generated recommendation responses are future work.

## System Architecture

![Milestone 1 system architecture](docs/images/milestone-1-architecture.png)

*The diagram represents implemented components only. It does not imply a unified restaurant-recipe pipeline or multimodal fusion.*

## Current Implementation — Milestone 1

### 1. Restaurant and Recipe Data Ingestion

**Restaurant ingestion**
- Loads unstructured restaurant descriptions from the California restaurant dataset.
- Uses IBM Granite 4 H Small for LLM-based structured extraction.
- Parses model responses and enriches records with application-managed metadata.
- Validates extracted records using the `Restaurant` Pydantic model.
- Supports stable record identifiers, batch processing, resume/retry handling, and extraction-error tracking.
- Saves successful records to `restaurants.json` and failed-record details to `restaurant_extraction_errors.json`.

**Recipe ingestion**
- Loads recipe records from `Recipes.json`.
- Maps source records to the `Recipe` Pydantic model.
- Associates recipe images using recipe IDs.
- Checks for duplicate recipe IDs, missing images, and unmatched image files.

Pydantic models are also defined for reviews and review images. However, ingestion and processing of the synthetic user-review dataset have not yet been implemented.

### 2. Recipe Text Retrieval

- **TF-IDF:** Keyword-based retrieval using scikit-learn.
- **Semantic Search:** Sentence Transformers (`all-MiniLM-L6-v2`, 384-dimensional embeddings).
- **Hybrid Search:** Reciprocal Rank Fusion combines TF-IDF and semantic rankings.

RRF currently combines the two text-retrieval rankings; it does not fuse text and image results.

### 3. Recipe Image Retrieval

- Uses CLIP (`openai/clip-vit-base-patch32`, ViT-B/32) to generate image embeddings.
- Generates 512-dimensional representations for recipe images.
- Persists embeddings in `recipe_image_embeddings.npz` and associated metadata in `recipe_image_metadata.json`.
- Supports image-to-image similarity retrieval using cosine similarity.

Image retrieval is independent from text retrieval. Similarity scores are ranking signals, not probabilities.

### 4. Initial Retrieval Evaluation

Text retrieval was evaluated using seven manually labelled queries and Precision@5.

| Retrieval Approach | Average Precision@5 |
|---|---:|
| TF-IDF | 0.486 |
| Semantic Search | 0.486 |
| Hybrid Search (RRF) | **0.543** |

**Observation:** Hybrid retrieval achieved the highest average Precision@5, approximately 11.8% higher than either baseline.

This is an initial prototype benchmark based on a small manually labelled query set, not a production-scale evaluation. Image retrieval was tested separately and is not included in the text benchmark.

See [`docs/retrieval-baseline.md`](docs/retrieval-baseline.md) for query-level evaluation details.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data modelling and validation | Pydantic |
| LLM-based extraction | IBM watsonx.ai, IBM Granite 4 H Small |
| Text embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Image embeddings | CLIP, ViT-B/32 |
| Keyword retrieval | TF-IDF, scikit-learn |
| Similarity search | Cosine similarity, NumPy |
| Hybrid ranking | Reciprocal Rank Fusion |
| Development | Jupyter Notebook, VS Code, Git |

## Repository Structure

```text
multimodal-rag-restaurant-recommender/
├── docs/
│   ├── images/
│   │   └── milestone-1-architecture.png
│   └── retrieval-baseline.md
├── src/
│   ├── domain/
│   ├── ingestion/
│   └── retrieval/
├── tests/
├── requirements.txt
├── test_config.py
└── .gitignore
```

Dataset files, generated embeddings, model caches, virtual environments, and environment secrets are kept outside version control.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/meghnagandhi24/multimodal-rag-restaurant-recommender.git
cd multimodal-rag-restaurant-recommender
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure data and credentials

The datasets and generated embeddings are not included in this repository. Place the required source files in the appropriate project data directories before running ingestion or retrieval workflows.

Restaurant extraction also requires IBM watsonx.ai credentials and project configuration. Keep credentials in a local `.env` file and never commit that file.

**Environment note:** Retrieval development and testing currently use Python 3.12. The IBM watsonx restaurant-ingestion workflow was developed and tested in a separate Python environment. A clean, unified cross-platform installation has not yet been validated.

## Current Status

**Milestone 1 — Initial Data and Retrieval Foundation**

- [x] Restaurant data extraction and structured validation
- [x] Restaurant batch processing, resume/retry, and error tracking
- [x] Recipe ingestion and image association
- [x] TF-IDF text retrieval
- [x] Semantic text retrieval
- [x] Hybrid text retrieval using RRF
- [x] CLIP image embeddings
- [x] Image-to-image similarity retrieval
- [x] Initial text and image retrieval testing

## Roadmap

### Milestone 2 — Multimodal Retrieval
- Integrate text and image retrieval workflows.
- Explore multimodal ranking and fusion strategies.
- Evaluate retrieval quality across modalities.

### Milestone 3 — Vector Database and RAG
- Integrate a vector database.
- Implement context-aware retrieval.
- Add grounded LLM-generated recommendations.

### Milestone 4 — Intelligent Recommendations
- Incorporate restaurant, recipe, and user-review context.
- Explore personalised recommendation strategies.
- Develop agentic recommendation workflows.

### Milestone 5 — Evaluation and Deployment
- Expand retrieval evaluation datasets and metrics.
- Assess relevance, latency, and recommendation quality.
- Develop a deployment-ready application.

## Project Objective

The long-term objective is to develop a modular multimodal AI recommendation architecture that brings together structured data, unstructured text, visual understanding, semantic retrieval, and LLM-powered reasoning.

This repository documents the engineering progression from independent data-ingestion and retrieval foundations toward a unified multimodal RAG-based recommendation system.
