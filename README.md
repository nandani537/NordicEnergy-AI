# ⚡ NordicEnergy AI

**Intelligent Energy Analytics with LLMs & RAG**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 🌍 Project Overview

NordicEnergy AI is an end-to-end AI project focused on retrieving, analysing and interpreting Norwegian energy information using Large Language Models, RAG and structured electricity data.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Energy Reports and APIs] --> B[Data Collection and Ingestion]
    B --> C[EDA and Data Preprocessing]
    C --> D[Document Chunking]
    C --> E[Structured Data Processing]
    D --> F[Embedding Generation]
    F --> G[Vector Database]
    G --> H[Semantic and Hybrid Search]
    E --> I[SQL Database]
    I --> J[Data Analytics]
    Q[User Question] --> H
    Q --> J
    H --> K[Context Augmentation]
    J --> K
    K --> L[LLM Generation]
    L --> M[Answer Validation and Evaluation]
    M --> N[Answer with Citations]
    N --> O[Application and Deployment]

    classDef completed fill:#18764B,color:#fff,stroke:#14532d
    classDef planned fill:#64748b,color:#fff
    classDef current fill:#215FA8,color:#fff

    class A,B,C,D,F completed
    class H current
    class E,G,I,J,Q,K,L,M,N,O planned
```

🟢 Implemented | 🔵 Current phase | ⚪ Planned integration

## 📚 Implementation Progress

| Lesson | Implementation | Status |
|---|---|---|
| [01](notebooks/01_llm_fundamentals.ipynb) | LLM fundamentals, tokenisation and hallucination | ✅ |
| [02](notebooks/02_data_collection_preprocessing.ipynb) | Data ingestion, EDA, cleaning and validation | ✅ |
| [03](notebooks/03_chunking_and_embeddings.ipynb) | Document chunking, multilingual embeddings and cosine similarity | ✅ |
| 04 | Semantic search and Top-K retrieval | 🔄 |
| 05 | Vector databases and basic RAG | Planned |
| 06 | Advanced RAG and evaluation | Planned |
| 07 | Energy analytics and AI agents | Planned |
| 08 | Application deployment and LLMOps | Planned |

## 📊 Experimental Results

| Experiment | Result |
|---|---|
| LLM without context | 0/5 correct price areas |
| LLM with context | 5/5 correct price areas |
| Insufficient context | Failed abstention |
| Energy reports collected | 2 |
| Original document pages | 155 |
| Validated page records | 154 |
| Generated text chunks | 1,128 |
| Embedding dimensions | 384 |
| English–Norwegian sentence similarity | 0.91 |
| Chunks exceeding model limit | 0 |

## 🔬 Document Processing Pipeline

```mermaid
flowchart LR
    A[2 PDF Reports] --> B[155 Pages]
    B --> C[154 Cleaned Pages]
    C --> D[1128 Chunks]
    D --> E[1128 × 384 Embeddings]

    style A fill:#215FA8,color:#fff
    style B fill:#3776AB,color:#fff
    style C fill:#087E88,color:#fff
    style D fill:#7546A5,color:#fff
    style E fill:#18764B,color:#fff
```

**Key findings:** Context augmentation improved the selected LLM response, while multilingual embeddings demonstrated promising cross-language similarity. Further retrieval evaluation and PDF extraction quality improvements are required.

## 🛠️ Technology Stack

**Implemented:** Python · Pandas · NumPy · PyMuPDF · PyTorch · Hugging Face · Sentence Transformers · Scikit-learn · Matplotlib

**Planned:** FAISS · PostgreSQL · FastAPI · Streamlit · Docker · Azure

## 📂 Data Sources

**Current:** [NVE](https://www.nve.no/)

**Planned:** [Statnett](https://www.statnett.no/) · [Elhub](https://elhub.no/) · [SSB](https://www.ssb.no/) · [MET Norway](https://api.met.no/)

## 👩‍💻 Author

**Nandani Rouniyar**

MSc Data Science | Oslo Metropolitan University (OsloMet)

Applied AI · LLMs · RAG · Energy Analytics

---

*Building reliable AI solutions for the energy sector.*
