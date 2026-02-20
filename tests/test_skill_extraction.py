import spacy
nlp = spacy.load("en_core_web_sm")
print(nlp("Backend developer skilled in Django").ents)

