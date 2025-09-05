import gensim.downloader as api

# Load pretrained word vectors
model = api.load("glove-wiki-gigaword-100")  

# Get the vector for a word
print(model["tower"])   # ✅ correct
print(len(model["tower"]))  # dimension size

# Find most similar words
print(model.most_similar("tower"))
