import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Încărcăm predicțiile ML
target = pd.read_csv("predictions_monza2025.csv")

# 2. Încărcăm modelul LLM (flan-t5-small)
MODEL_NAME = "google/flan-t5-small"
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
mdl = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def ask_llm(prompt: str) -> str:
    inp = tok(prompt, return_tensors="pt")
    out = mdl.generate(**inp, max_new_tokens=200)
    return tok.decode(out[0], skip_special_tokens=True)

# 3. Corpus minimal de circuite (pentru RAG simplu)
circuite = {
    "Monza": "Monza este poreclit Templul vitezei. Circuit rapid, cu linii drepte lungi și șicane. Solicită frânele și motorul, dar permite depășiri spectaculoase.",
    "Monaco": "Monaco este un circuit stradal foarte îngust. Este dificil de depășit, necesită precizie maximă și avantaj major la calificări.",
    "Spa": "Circuitul Spa-Francorchamps are viraje rapide precum Eau Rouge și Raidillon. Este un circuit lung și tehnic, adesea influențat de vreme schimbătoare."
}

# 4. Modul explicații pentru predicții
def explain_predictions(top_n=3):
    subset = target.sort_values("proba_top10", ascending=False).head(top_n)
    for _, row in subset.iterrows():
        prompt = f"""
Pilotul {row['driver']} ({row['constructor']}) are o probabilitate de {row['proba_top10']:.2f}
să termine în top 10 la Monza 2025.
Explică în câteva propoziții de ce ar putea performa bine la Monza,
ținând cont că e un circuit rapid (Templul vitezei).
"""
        print(f"\n=== Explicație pentru {row['driver']} ===")
        print(ask_llm(prompt))

# 5. Modul întrebări despre circuit (Q&A simplu + context RAG)
def ask_about_circuit(circuit_name, question):
    context = circuite.get(circuit_name, "Nu există informații pentru acest circuit.")
    prompt = f"Context: {context}\nÎntrebare: {question}\nRăspuns:"
    print(f"\n=== Întrebare despre {circuit_name} ===")
    print(ask_llm(prompt))

# MAIN
if __name__ == "__main__":
    print(" Explicații pentru predicțiile ML (Top 3 piloți):")
    explain_predictions(top_n=3)

    print("\n Întrebări despre circuite:")
    ask_about_circuit("Monza", "Ce provocări aduce Monza pentru frâne și motor?")
    ask_about_circuit("Monaco", "De ce este greu să depășești la Monaco?")