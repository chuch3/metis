<div align="center">

# metis

![logo](img/logo.jpg) 


Metis: LLM-augmented reviewer engine that finds what a review praises or criticizes, aspect by aspect.

</div>

## Todo

- Prefer to implement the gradient, slicing, sampling (topics covered in lecture) according to your algorithm 

- Model
    - [x] Hyperparameter tuning (Parameter Justification) 
    - [x] Prediction
    - [x] Early stopping
    - [ ] Eval graphs

- [ ] Web scraper (Data ingestion) -> DistilBERT with BERT-SPC -> output in Gradio

- [ ] Selective paraphrasing to prevent semantic drift

- [ ] LLM Augmentation from BERT-SPC's output
    - use a prompt-based method or a small LLM (such as calling an API) to do zero-shot/few-shot on the same SemEval test set, then compare it with your DistilBERT results. 

- [ ] Reviewer Agentic architecture
    - Accepts input (text box, image OCR, web-scraping)
    - Returns aspect sentiment table

- Manual distillation/quantization (ONYX) 
