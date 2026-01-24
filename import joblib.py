import joblib

# Cargamos el archivo binario
bundle = joblib.load('sentiment_bundle.joblib')

print("\n--- RESULTADO DE LA INSPECCIÓN ---")
if isinstance(bundle, dict):
    print(f"El archivo es un DICCIONARIO. Sus llaves son: {list(bundle.keys())}")
else:
    print(f"El archivo NO es un diccionario. Es un objeto de tipo: {type(bundle)}")