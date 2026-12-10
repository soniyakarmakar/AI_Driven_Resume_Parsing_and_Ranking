import os
import re
import pdfplumber
import numpy as np

from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


# 1. Read Resume PDF
def read_resume(file_path):

    text = ""

    with pdfplumber.open(file_path) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


# 2. Read Job Description
def read_job_description(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


# 3. Preprocess Text
def preprocess_text(text):

    text = text.lower()

    words = re.findall(r'\b[a-zA-Z0-9+#.]+\b', text)

    return words


# 4. Extract Candidate Name
def extract_name(text):

    lines = text.split("\n")

    for line in lines[:10]:

        line = line.strip()

        if not line:
            continue

        if "@" in line:
            continue

        if re.search(r'\d', line):
            continue

        if any(word in line.lower() for word in
               ["resume", "curriculum vitae", "phone",
                "email", "contact", "address", "profile"]):
            continue

        if len(line.split()) <= 4 and len(line) <= 50:

            return line

    return "Name Not Found"


# 5. Extract Email
def extract_email(text):

    match = re.search(
        r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',
        text
    )

    return match.group(0) if match else "Not Found"


# 6. Extract Skills
def extract_skills(text):

    text = text.lower()

    skills_list = [
        "Python",
        "Java",
        "C",
        "C++",
        "Machine Learning",
        "Data Analysis",
        "SQL",
        "Pandas",
        "NumPy",
        "NLP",
        "Word2Vec",
        "HTML",
        "CSS",
        "JavaScript",
        "React",
        "Node.js",
        "Deep Learning",
        "Excel",
        "Communication"
    ]

    found_skills = []

    for skill in skills_list:

        if skill == "C":

            if re.search(r'(?<![a-zA-Z])c(?![a-zA-Z+#])', text):
                found_skills.append(skill)

        else:

            if skill.lower() in text:
                found_skills.append(skill)

    return found_skills


# 7. Calculate Skill Match
def calculate_skill_match(resume_skills, job_skills):

    if len(job_skills) == 0:
        return 0

    matched_skills = set(resume_skills) & set(job_skills)

    score = (len(matched_skills) / len(job_skills)) * 100

    return score


# 8. Train Word2Vec Model
def train_word2vec(all_texts):

    sentences = []

    for text in all_texts:

        words = preprocess_text(text)

        if words:
            sentences.append(words)

    if not sentences:
        return None

    model = Word2Vec(
        sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        epochs=100
    )

    return model


# 9. Convert Text into Vector
def get_vector(text, model):

    words = preprocess_text(text)

    if model is None:
        return np.zeros(100)

    word_vectors = []

    for word in words:

        if word in model.wv:
            word_vectors.append(model.wv[word])

    if len(word_vectors) == 0:
        return np.zeros(100)

    return np.mean(word_vectors, axis=0)


# 10. Calculate Word2Vec Similarity
def calculate_similarity(job_vector, resume_vector):

    if np.linalg.norm(job_vector) == 0:
        return 0

    if np.linalg.norm(resume_vector) == 0:
        return 0

    score = cosine_similarity(
        [job_vector],
        [resume_vector]
    )[0][0] * 100

    return max(0, min(score, 100))


# 11. Calculate TF-IDF Similarity
def calculate_tfidf_similarity(job_vector, resume_vector):

    score = cosine_similarity(
        [job_vector],
        [resume_vector]
    )[0][0] * 100

    return max(0, min(score, 100))


# 12. Main Ranking Function
def main(selected_files=None, job_description_path=None):

    resume_folder = "resumes"

    job_file = job_description_path or "job_description.txt"

    # Read Job Description
    job_description = read_job_description(job_file)

    job_skills = extract_skills(job_description)

    # Get Resume Files
    if selected_files is None:

        selected_files = [
            file for file in os.listdir(resume_folder)
            if file.lower().endswith(".pdf")
        ]

    candidates = []
    all_texts = []

    # Read Multiple Resumes
    for file_name in selected_files:

        file_path = os.path.join(resume_folder, file_name)

        if not os.path.exists(file_path):
            print("File not found:", file_path)
            continue

        if not file_name.lower().endswith(".pdf"):
            continue

        try:

            resume_text = read_resume(file_path)

            if not resume_text.strip():
                print("No readable text in:", file_name)
                continue

            name = extract_name(resume_text)

            email = extract_email(resume_text)

            skills = extract_skills(resume_text)

            candidates.append({

                "name": name,
                "email": email,
                "skills": skills,
                "text": resume_text

            })

            all_texts.append(resume_text)

        except Exception as error:

            print("Error reading", file_name, ":", error)

    if not candidates:
        print("No readable PDF resumes found!")
        return []

    # Add Job Description
    all_texts.append(job_description)

    # Train Word2Vec
    model = train_word2vec(all_texts)

    # Prepare TF-IDF
    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(
        [job_description] +
        [candidate["text"] for candidate in candidates]
    )

    job_tfidf_vector = tfidf_matrix[0]

    # Calculate Scores
    for i, candidate in enumerate(candidates):

        resume_text = candidate["text"]

        resume_skills = candidate["skills"]

        # Word2Vec Score
        job_vector = get_vector(job_description, model)

        resume_vector = get_vector(resume_text, model)

        word2vec_score = calculate_similarity(
            job_vector,
            resume_vector
        )

        # TF-IDF Score
        resume_tfidf_vector = tfidf_matrix[i + 1]

        tfidf_score = calculate_tfidf_similarity(
            job_tfidf_vector.toarray()[0],
            resume_tfidf_vector.toarray()[0]
        )

        # Skill Match Score
        skill_score = calculate_skill_match(
            resume_skills,
            job_skills
        )

        # Final Score
        final_score = (
            0.20 * word2vec_score +
            0.40 * tfidf_score +
            0.40 * skill_score
        )

        # Save Scores
        candidate["word2vec_score"] = word2vec_score

        candidate["tfidf_score"] = tfidf_score

        candidate["skill_score"] = skill_score

        candidate["final_score"] = final_score

    # Sort Candidates
    candidates.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    # Display Results
    print("\n========== RESUME RANKING RESULTS ==========\n")

    for i, candidate in enumerate(candidates):

        print("Rank:", i + 1)

        print("Candidate:", candidate["name"])

        print("Email:", candidate["email"])

        print("Skills:", ", ".join(candidate["skills"]))

        print("Word2Vec Score:",
              round(candidate["word2vec_score"], 2), "%")

        print("TF-IDF Score:",
              round(candidate["tfidf_score"], 2), "%")

        print("Skill Match:",
              round(candidate["skill_score"], 2), "%")

        print("Final Score:",
              round(candidate["final_score"], 2), "%")

        print("------------------------------------------")

    return candidates


# 13. Run Directly
if __name__ == "__main__":

    main()