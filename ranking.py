
import pdfplumber
import re
import numpy as np

from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity


# 1. Read resume PDF
def read_resume(file_path):

    text = ""

    with pdfplumber.open(file_path) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text = text + page_text + "\n"

    return text


# 2. Read job description
def read_job_description(file_path):

    with open(file_path, "r", encoding="utf-8") as file:

        text = file.read()

    return text


# 3. Preprocess text
def preprocess_text(text):

    text = text.lower()

    words = re.findall(r'\b[a-zA-Z0-9+#.]+\b', text)

    return words


# 4. Create Word2Vec model
def train_word2vec(resume_text, job_description):

    resume_words = preprocess_text(resume_text)

    job_words = preprocess_text(job_description)

    sentences = [resume_words, job_words]

    model = Word2Vec(
        sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        epochs=100
    )

    return model


# 5. Convert text into vector
def get_vector(text, model):

    words = preprocess_text(text)

    vectors = []

    for word in words:

        if word in model.wv:

            vectors.append(model.wv[word])

    if len(vectors) == 0:

        return np.zeros(100)

    return np.mean(vectors, axis=0)


# 6. Calculate similarity
def calculate_similarity(resume_text, job_description, model):

    resume_vector = get_vector(resume_text, model)

    job_vector = get_vector(job_description, model)

    similarity = cosine_similarity(
        [resume_vector],
        [job_vector]
    )

    score = similarity[0][0] * 100

    return score


# 7. Main program
if __name__ == "__main__":

    resume_path = "resumes/sample_resume.pdf"

    job_path = "job_description.txt"

    resume_text = read_resume(resume_path)

    job_description = read_job_description(job_path)

    model = train_word2vec(
        resume_text,
        job_description
    )

    score = calculate_similarity(
        resume_text,
        job_description,
        model
    )

    print("\n========== AI RESUME RANKING ==========")

    print("Candidate: Kahkasha Naaz")

    print("Word2Vec Similarity Score:",
          round(score, 2), "%")
