from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch, pandas as pd

MODEL_NAME = "google/flan-t5-small"
EMB_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"

def load_models():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    emb = SentenceTransformer(EMB_NAME)
    return tok, mdl, emb

def build_corpus_embeddings(corpus_csv: str):
    df = pd.read_csv(corpus_csv)
    texts = df["text"].astype(str).tolist()
    emb_model = SentenceTransformer(EMB_NAME)
    corpus_emb = emb_model.encode(texts, convert_to_tensor=True)
    return df, corpus_emb, emb_model

def retrieve(df, corpus_emb, emb_model, question: str, k: int = 2):
    q_emb = emb_model.encode([question], convert_to_tensor=True)
    scores = util.cos_sim(q_emb, corpus_emb)[0]
    topk = torch.topk(scores, k)
    ctx = "\n".join(df.iloc[i]["text"] for i in topk.indices.tolist())
    return ctx

def answer(question: str, context: str, tok, mdl, max_new_tokens: int = 120) -> str:
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer in 2-4 sentences and stay consistent with the context."
    x = tok(prompt, return_tensors="pt")
    y = mdl.generate(**x, max_new_tokens=max_new_tokens)
    return tok.decode(y[0], skip_special_tokens=True)

if __name__ == "__main__":
    tok, mdl, emb = load_models()
    df, corpus_emb, emb_model = build_corpus_embeddings("f1_circuits_corpus.csv")
    q = "What matters most at Monza and why could a strong grid position help?"
    ctx = retrieve(df, corpus_emb, emb_model, q, k=2)
    print(answer(q, ctx, tok, mdl))
