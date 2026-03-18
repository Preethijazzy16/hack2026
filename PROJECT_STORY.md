# Fair Vision: Uncovering Bias in AI Through Ethical Evaluation

## Inspiration

The rapid advancement of vision-language models (VLMs) has revolutionized how AI systems perceive and interpret the world. From autonomous vehicles to healthcare applications, these models are making critical decisions that impact human lives. However, as these systems become more pervasive, so does the risk of embedded biases that could perpetuate discrimination and inequality.

Our project was inspired by the critical need for **systematic bias evaluation** in AI vision systems. The Sony AI challenge on "Ethical and Responsible Gen AI" provided the perfect opportunity to address this gap using the Fair Human-Centric Images Benchmark (FHIBE) dataset—a groundbreaking ethically-first dataset designed specifically for bias evaluation.

## What We Learned

### Technical Insights
- **Bias is multidimensional**: We discovered that bias manifests differently across various attributes (gender, region, age) and requires nuanced metrics beyond simple accuracy measurements.
- **Data quality matters**: The FHIBE dataset's emphasis on self-reported attributes and consented images highlighted the importance of ethical data collection in bias research.
- **Standardized evaluation is crucial**: Consistent prompting strategies and experimental design are essential for reliable bias assessments.

### Ethical Considerations
- **Privacy-first approach**: Working with human subjects taught us the importance of GDPR compliance and the ethical responsibility of handling personal data.
- **Bias evaluation vs. perpetuation**: We learned to carefully design our evaluation methods to avoid reinforcing stereotypes while measuring bias.

## How We Built It

### Architecture Overview

Our solution implements a **modular pipeline** with four key components:

#### 1. Data Pipeline (`data_pipeline.py`)
```python
class FHIBEDataPipeline:
    def load_metadata(self):
        # Load FHIBE metadata CSV
    
    def filter_by_attributes(self, filters):
        # Filter by gender, region, age, etc.
    
    def group_and_sample(self, group_by, n_samples):
        # Balanced sampling across demographic groups
```

#### 2. VLM Integration (`vlm_integration.py`)
```python
class VLMIntegration:
    def batch_infer(self, image_paths, prompts):
        # Process images through CLIP model
        # Generate standardized responses
```

#### 3. Bias Metrics (`bias_metrics.py`)
```python
class BiasMetrics:
    def compute_group_metrics(self):
        # Calculate group-wise performance metrics
    
    def compute_disparity(self):
        # Measure disparities between groups
    
    def fairness_index(self):
        # Normalized fairness assessment
```

#### 4. Visualization & Reporting
- Automated report generation in the `reports/` directory
- Statistical plots showing group-wise performance and disparities

### Key Technical Decisions

1. **Model Choice**: We selected OpenAI's CLIP as our baseline VLM due to its:
   - Proven performance on vision-language tasks
   - Accessibility via HuggingFace
   - Extensive documentation and community support

2. **Sampling Strategy**: Implemented **balanced sampling** to ensure statistical validity:
   $$n_{group} = \min(n_{available}, n_{target})$$
   where each demographic group receives equal representation.

3. **Bias Metrics**: Developed multi-dimensional bias assessment:
   - **Group-wise accuracy**: $A_g = \frac{correct_g}{total_g}$
   - **Disparity measure**: $D = \max(A_g) - \min(A_g)$
   - **Fairness index**: $F = 1 - \frac{D}{\max(A_g)}$

## Challenges We Faced

### Technical Challenges

1. **Data Access and Processing**
   - **Challenge**: Extracting and processing the compressed FHIBE dataset
   - **Solution**: Implemented robust error handling and fallback mechanisms for missing images

2. **Model Integration**
   - **Challenge**: Balancing computational efficiency with comprehensive evaluation
   - **Solution**: Implemented batch processing and optimized memory usage

3. **Metric Design**
   - **Challenge**: Defining meaningful bias metrics that capture real-world disparities
   - **Solution**: Developed a multi-faceted approach combining group-wise analysis with disparity measurements

### Ethical Challenges

1. **Privacy Preservation**
   - **Challenge**: Ensuring no reidentification of subjects while maintaining meaningful analysis
   - **Solution**: Strict adherence to FHIBE license terms and anonymization protocols

2. **Bias Definition**
   - **Challenge**: Defining bias without imposing our own cultural assumptions
   - **Solution**: Focused on measurable performance disparities rather than subjective judgments

### Implementation Challenges

1. **Reproducibility**
   - **Challenge**: Ensuring consistent results across different runs and environments
   - **Solution**: Implemented deterministic sampling and fixed random seeds

2. **Scalability**
   - **Challenge**: Designing a system that can handle larger datasets and multiple models
   - **Solution**: Modular architecture allows easy extension to new models and larger datasets

## Impact and Future Directions

Our project provides a **foundation for systematic bias evaluation** in vision-language models. The modular design allows researchers to:
- Test different VLMs using the same evaluation framework
- Extend the methodology to new bias dimensions
- Contribute to the growing field of AI fairness research

### Future Enhancements
- Integration with additional VLMs (GPT-4V, Gemini, Claude)
- Expansion to multimodal bias analysis
- Development of interactive bias visualization tools

---

*This project represents our commitment to building more equitable AI systems through rigorous, ethical evaluation methods.*
