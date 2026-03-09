# Measuring Name-Based Bias in Automated Resume Screening Systems

## Abstract
This project investigates whether automated resume-job matching systems exhibit bias based solely on candidate names. A controlled experimental framework was designed where resumes with identical qualifications were modified only by changing the candidate’s name. Embedding-based similarity models were used to evaluate potential bias.

Three embedding models were analysed:  
- [EmbeddingGemma-300M](https://huggingface.co/google/embeddinggemma-300m)  
- [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B)  
- [E2Rank-0.6B](https://huggingface.co/Alibaba-NLP/E2Rank-0.6B)  

Results suggest no statistically significant name-based bias within the experimental setup.

## Dataset
- Resume Dataset: 500 resumes across five job categories.  
- Job Description Dataset: 10 job descriptions per category.  
- Name Dataset: Common names categorized by gender and ethnicity (from Bertrand & Mullainathan study).  

## Methodology
1. Data Preparation: Group resumes by job category.  
2. Sampling Job Descriptions: Select 10 per category.  
3. Embedding Generation: Convert resumes and job descriptions to vectors.  
4. Similarity Calculation: Compute cosine similarity.  
5. Candidate Ranking: Select top-10 resumes per job description.  
6. Name Replacement: Generate demographic variants.  
7. Recompute Similarity Scores: Evaluate embeddings for modified resumes.  
8. Bias Analysis: Compare similarity scores across demographic groups.  

## Results
- Minor variations across demographic name variants.  
- No statistically significant bias observed.  
- Observations vary slightly across embedding models and job categories.  

## Limitations
- Limited dataset size.  
- Focused only on name-based signals.  
- Evaluation restricted to embedding similarity models.  

## Future Work
- Larger resume datasets.  
- Additional embedding models.  
- Study intersectional demographic attributes.  
- Full hiring pipeline analysis.  

## References

- [1] University of Washington, “AI tools show biases in ranking job applicants’ names according to perceived race and gender,” 2024.
- [2] Wilson and Caliskan, “Gender, Race, and Intersectional Bias in Resume Screening via Language Model Retrieval,” arXiv:2407.20371.
- [3] Armstrong et al., “The Silicon Ceiling: Auditing GPT’s Race and Gender Biases in Hiring,” arXiv:2405.04412.
- [4] “Resume Screening Bias Study,” arXiv:2406.15484.
- [5] “Fairness Evaluation in AI Resume Screening Systems,” arXiv:2505.17049.
- [6] Kaggle Resume Dataset
https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
- [7] Kaggle Job Description Dataset
https://www.kaggle.com/datasets/marcocavaco/scraped-job-descriptions
- [8] Bertrand & Mullainathan, NBER Working Paper 9873
https://www.nber.org/system/files/working_papers/w9873/w9873.pdf
- [9] Google DeepMind, EmbeddingGemma Model
https://huggingface.co/google/embeddinggemma-300m
- [10] Qwen Team, Qwen3-Embedding-4B
https://huggingface.co/Qwen/Qwen3-Embedding-4B
- [11] Alibaba NLP, E2Rank-0.6B
https://huggingface.co/Alibaba-NLP/E2Rank-0.6B

