<div align="center">

# metis

![logo](img/logo.jpg) 


Metis: LLM-augmented reviewer engine that finds what a review praises or criticizes, aspect by aspect.

</div>

## Todo

- Prefer to implement the gradient, slicing, sampling (topics covered in lecture) according to your algorithm 

- Model
    - [x] Hyperparameter tuning (Parameter Justification) 
        - Best prediction of macro-f1
    - [x] Prediction
    - [x] Early stopping

- [ ] Implicit aspect sentiment analysis
    - https://github.com/NUSTM/ACOS

- [ ] Multilingual, chinese/japanese?
- [ ] Get docker working

- [ ] Missing input error request


- [ ] Selective paraphrasing to prevent semantic drift

- LLM Augmentation from BERT-SPC's output
    - use a prompt-based method or a small LLM (such as calling an API) to do zero-shot/few-shot on the same SemEval test set, then compare it with your DistilBERT results. 

- Reviewer Agentic architecture
    - Accepts input (text box, image OCR, web-scraping)
    - Returns aspect sentiment table

