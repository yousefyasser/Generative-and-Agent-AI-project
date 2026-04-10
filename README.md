## Run instructions

- Run Qwen2.5-3B_finetuning.ipynb, which loads dataset and finetunes the model then saves the weights of the trained model on Kaggle
- Install all dependencies `pip install -r -> requirements.txt`
- Run main.py `python3 main.py` (Load dataset -> Loads the finetuned model -> output model predictions -> map decision using playbook rules -> save to runtrace following the schema)
- Run metrics.py `python3 metrics.py` (this outputs evaluation_metrics.csv)
