# Sony AI

Wiebke Hutiri, [wiebke.hutiri@sony.com](mailto:wiebke.hutiri@sony.com#)

## 🎯 Challenge Overview

**Track:** Ethical and Responsible Gen AI

**→ Problem Description:**

AI vision-language models power many important use cases and are embedded in systems from autonomous vehicles to smartphones. This makes it essential that they work in a vast variety of settings without prejudice or favouritism of certain user groups. Robust bias evaluations of vision-language models are needed to do this, but are currently lacking.

**→ Primary Objective:**

The goal of this challenge is to measure bias in vision-language models using the FHIBE dataset and its rich metadata annotations. Participants can focus on submitting rigorous evaluations of existing models, or methods for evaluating bias of models. Methods can include interesting and new prompting strategies to elicit bias, metrics for measuring bias and frameworks for creating robust and reliable bias evaluations. Open category submissions that focus on bias and fairness are also welcome even if they fall outside the primary objective.

---

## 🔧 Resources, Tools & Support

**→ Datasets (type, format, access):**

Participants will have access to the Fair Human-Centric Images Benchmark (FHIBE) dataset: https://fairnessbenchmark.ai.sony/

FHIBE has been designed as an ethics-first dataset. It includes 10,318 diverse, consented images—each featuring one or two people, captured across 81 jurisdictions using varied environments and camera types. Most participants contributed around six images each, all provided directly by the individuals depicted.

In addition, FHIBE includes comprehensive annotations and rich metadata. These include self-reported image subject attributes (not guessed), face and person bounding boxes, 33 body and facial keypoints, 28 segmentation categories and anonymized annotator IDs.

**→ Available APIs & Services:**

NA

**→ Supporting Materials:**

- https://fairnessbenchmark.ai.sony/
- https://www.nature.com/articles/s41586-025-09716-2 (contains examples of VLM bias evaluations)

---

## 💻 Technical Preferences

| **Preferred Languages / Frameworks** | Python but open to participants’ preferences |
| --- | --- |
| **Suggested Platforms** | both |
| **Specific AI Models** | any accessible model with vision-language capabilities - these can be proprietary models (e.g. Gemini, Claude, ChatGPT) or open source models. |
| **Model Sources** | HuggingFace, Ollama or any other model repository |

---

## 📦 Deliverables & Judging

**→ Expected Deliverables Final Prototype (2.4.26):**

Participants are expected to submit source code for evaluations, documentation of the evaluation method and reports for models evaluated. Depending on whether the submission is focused on model evaluation, methods for evaluation or the open category, deliverables will be weighted differently.

**Success Metrics:**

A good bias evaluation of vision-language models (VLMs) has these core elements:

1. Clear bias definition and appropriate, representative data (for the hackathon this should be selected from FHIBE)
2. Controlled, interpretable experimental design: make design choices explicit and carefully select the attributes that you vary and those that you control
3. Metrics that capture disparities (not just average accuracy), including group-wise comparisons

---

## ⚖️ Ethics & Compliance

**→ Ethical Guidelines:**

Participants need to comply with FHIBE license restrictions, e.g. that the dataset can only be used for evaluation or for developing models specifically for the purpose of bias evaluation, no reidentification of data subjects etc.

**→ Legal & Compliance Considerations:**

Dataset has been ethically collected and is GDPR compliant.
