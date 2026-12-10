
import os
import csv

from flask import Flask, render_template, request, send_file, redirect, url_for
from werkzeug.utils import secure_filename

from multiple_ranking import main


app = Flask(__name__)

UPLOAD_FOLDER = "resumes"
JOB_FOLDER = "job_descriptions"
REPORT_FILE = "ranking_report.csv"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(JOB_FOLDER, exist_ok=True)


# Home page
@app.route("/")
def home():

    return render_template("index.html")


# Upload resumes and job description
@app.route("/upload", methods=["POST"])
def upload():

    files = request.files.getlist("resumes")
    job_file = request.files.get("job_description")

    if not job_file or not job_file.filename:
        return "Please upload a job description file!"

    if not job_file.filename.lower().endswith(".txt"):
        return "Job description must be a TXT file!"

    if not any(
        file and file.filename and file.filename.lower().endswith(".pdf")
        for file in files
    ):
        return "Please upload at least one PDF resume!"

    # Save job description
    job_path = os.path.join(
        JOB_FOLDER,
        "current_job_description.txt"
    )

    job_file.save(job_path)

    # Save uploaded resumes
    for file in files:

        if file and file.filename.lower().endswith(".pdf"):

            filename = secure_filename(file.filename)

            if not filename:
                continue

            file_path = os.path.join(
                UPLOAD_FOLDER,
                filename
            )

            file.save(file_path)

    # Get all PDF resumes
    all_resume_files = [
        filename
        for filename in os.listdir(UPLOAD_FOLDER)
        if filename.lower().endswith(".pdf")
    ]

    # Rank all resumes
    candidates = main(all_resume_files, job_path)

    if not candidates:
        return "No readable PDF resumes found!"

    # Create CSV report
    with open(
        REPORT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Rank",
            "Candidate Name",
            "Email",
            "Skills",
            "Word2Vec Score",
            "TF-IDF Score",
            "Skill Match",
            "Final Score"
        ])

        for i, candidate in enumerate(candidates):

            writer.writerow([
                i + 1,
                candidate["name"],
                candidate["email"],
                ", ".join(candidate["skills"]),
                round(candidate["word2vec_score"], 2),
                round(candidate["tfidf_score"], 2),
                round(candidate["skill_score"], 2),
                round(candidate["final_score"], 2)
            ])

    return render_template(
        "results.html",
        candidates=candidates
    )


# Download ranking report
@app.route("/download")
def download():

    if not os.path.exists(REPORT_FILE):
        return "Please rank resumes first!"

    return send_file(
        REPORT_FILE,
        as_attachment=True,
        download_name="AI_Resume_Ranking_Report.csv"
    )


# Clear all uploaded resumes
@app.route("/clear", methods=["POST"])
def clear_resumes():

    for filename in os.listdir(UPLOAD_FOLDER):

        file_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        if filename.lower().endswith(".pdf") and os.path.isfile(file_path):
            os.remove(file_path)

    # Delete old ranking report
    if os.path.exists(REPORT_FILE):
        os.remove(REPORT_FILE)

    return redirect(url_for("home"))


if __name__ == "__main__":

    app.run(debug=True)
