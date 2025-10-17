# RAGPlusSystem Product Overview

RAGPlusSystem is a modular Retrieval-Augmented Generation system that implements dual pipeline architecture for enhanced question answering with strict context control.

## Core Concept

The system provides two distinct operational modes:
- **RAG Mode**: Retrieves only knowledge corpus entries relevant to the query
- **RAG+ Mode**: Retrieves knowledge corpus + related application corpus entries

## Key Differentiator

**Strict Context Control**: The system explicitly instructs the LLM to use only retrieved data and not rely on pre-trained knowledge, preventing hallucination and ensuring responses are grounded in the provided corpus.

## Target Domain

Currently focused on **Financial Mathematics** education with sample data including:
- Knowledge corpus: Concepts like Simple Interest, Compound Interest, Banker's Gain
- Application corpus: Worked problems with step-by-step solutions and formulas

## Value Proposition

- **Educational Tool**: Provides both conceptual understanding (RAG) and practical application (RAG+)
- **Modular Architecture**: Pluggable retrievers and LLM providers for flexibility
- **Production Ready**: Comprehensive error handling, logging, and configuration management