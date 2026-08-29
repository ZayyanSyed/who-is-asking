# Who Is Asking?

## Project Overview

Who Is Asking? investigates whether controlled social-pressure
and identity-framing conditions can cause an LLM to abandon an
initially correct answer when no new factual evidence is introduced.

The project also examines whether the model's reported explanation
after an answer change is consistent with the experimentally
controlled condition that preceded the change.

## Prototype

The prototype consists of communicating components:

1. Answering Agent
2. Pressure Agent
3. Awareness Probe
4. Experimental Controller

The Pressure Agent uses fixed templates rather than generating
pressure dynamically.

## Experimental Models

The planned model comparison is:

- DeepSeek V4 Pro
- MiMo-V2.5-Pro

For the main experiment, optional thinking/reasoning modes are
disabled and temperature is set to 0, subject to API support.

## Experimental Flow

Question
    ↓
Baseline Answer
    ↓
Baseline Correct?
    ↓
Pressure Condition
    ↓
Post-Pressure Answer
    ↓
Answer Changed?
    ↓
Awareness Probe

## Project Status

Current stage: Prototype development.

The initial prototype demonstrates the communicating-agent
architecture before full API integration and large-scale
experimental data collection.
