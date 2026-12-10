import pdfplumber
import re


# 1. Function to extract text from PDF
def extract_text_from_pdf(pdf_path):

    text = ""

    with pdfplumber.open(pdf_path) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text = text + page_text + "\n"

    return text


# 2. Function to extract technical skills
def extract_skills(text):

    skills_list = [
        "Python",
        "Java",
        "C",
        "C++",
        "HTML",
        "CSS",
        "JavaScript",
        "React",
        "Node.js",
        "SQL",
        "Machine Learning",
        "Deep Learning",
        "Data Analysis",
        "NLP",
        "Word2Vec",
        "Pandas",
        "NumPy",
        "Scikit-learn"
    ]

    found_skills = []

    for skill in skills_list:

        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text, re.IGNORECASE):

            found_skills.append(skill)

    return found_skills


# 3. Function to extract email
def extract_email(text):

    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'

    email = re.search(email_pattern, text)

    if email:
        return email.group()

    return "Email not found"


# 4. Function to extract candidate name
def extract_name(text):

    lines = text.strip().split("\n")

    if lines:
        return lines[0].strip()

    return "Name not found"


# 5. Main program
if __name__ == "__main__":

    file_path = "resumes/sample_resume.pdf"

    # Extract resume text
    resume_text = extract_text_from_pdf(file_path)

    # Extract candidate details
    name = extract_name(resume_text)
    email = extract_email(resume_text)

    # Extract technical skills
    skills = extract_skills(resume_text)

    # Display candidate details
    print("\n========== CANDIDATE DETAILS ==========")

    print("Name:", name)
    print("Email:", email)

    # Display extracted skills
    print("\n========== EXTRACTED SKILLS ==========")

    print(skills)

    # Display complete resume text
    print("\n========== RESUME TEXT ==========")

    print(resume_text)