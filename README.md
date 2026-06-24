## Run instructions

- Run Qwen2.5-3B_finetuning.ipynb, which loads dataset and finetunes the model then saves the weights of the trained model on Kaggle
- Install all dependencies `pip install -r requirements.txt`
- Install Milestone 2 vector retrieval dependency `pip install pinecone`
- For Pinecone-backed vector retrieval set environment variables before running:
	- `export PINECONE_API_KEY=<your_key>`
- Run main.py `python3 main.py` (Load dataset -> Loads the finetuned model -> output model predictions -> map decision using playbook rules -> save to runtrace following the schema)
- Run Vector RAG branch `python3 main.py --retrieval-mode=vector`
- Run metrics.py `python3 metrics.py` (this outputs evaluation_metrics.csv)
