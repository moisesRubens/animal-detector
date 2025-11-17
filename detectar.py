from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

# Carregar modelo
modelo = MobileNetV2(weights='imagenet')

def identificar_animal(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = modelo.predict(x)
    resultados = decode_predictions(preds, top=5)[0]

    # Classes relacionadas a gatos
    gatos = [
        "tabby", "tiger_cat", "Persian_cat", "Siamese_cat",
        "Egyptian_cat", "lynx", "cougar"
    ]

    # Classes relacionadas a cachorros (todos os tipos)
    cachorros = [r[1] for r in resultados if "dog" in r[1]]

    # Verificar se é gato
    for _, nome, prob in resultados:
        if nome in gatos:
            return "gato"

    # Verificar se é cachorro
    for _, nome, prob in resultados:
        if "dog" in nome:
            return "cachorro"

    return "animal desconhecido"

print("Espécie detectada:", identificar_animal("foto.jpg"))
import tensorflow as tf
import tensorflow.keras.applications.mobilenet_v2 as mobilenet
from tensorflow.keras.preprocessing import image
import numpy as np

modelo = mobilenet.MobileNetV2(weights='imagenet')

def identificar(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = mobilenet.preprocess_input(x)
    preds = modelo.predict(x)
    resultado = mobilenet.decode_predictions(preds, top=3)[0]
    print("Resultados:")
    for r in resultado:
        print(r)
        
identificar("foto.jpg")
