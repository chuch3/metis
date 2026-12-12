<div align="center">

# metis

![logo](img/logo.jpg) 


Metis: LLM-augmented reviewer engine that finds what a review praises or criticizes, aspect by aspect.

</div>

## Todo

- Prefer to implement the gradient, slicing, sampling (topics covered in lecture) according to your algorithm 

- [x] Hyperparameter tuning (Parameter Justification) 
    - Best prediction of macro-f1
- [x] Prediction, Early stopping
- [x] LLM Augmentation from BERT-SPC's output
    - use a prompt-based method or a small LLM (such as calling an API) to do zero-shot/few-shot on the same SemEval test set, then compare it with your DistilBERT results. 
- [x] Adversial regularization or Fast Gradient Method
- [x] Basic UI and FastAPI backend

- [ ] FGM + LLM Augmentation comparison for regularization to deal with error 
& grammar issues

- [ ] Implicit aspect sentiment analysis
    - https://github.com/NUSTM/ACOS

- [x] Reviewer Agentic architecture
    - [x] Simple BS4 html scraper for shopify ecomerce links with Groq Cloud LLM
    - Or.. tokopedia data or other ingestion source to be swapped 
    - playwright/chromium (heavy infrastructure build dataset once, 
    and then lightweight model locally for the demo)

- [ ] Docker for backend and frontend files

- [ ] Selective paraphrasing to prevent semantic drift



